"""Exploratory (DEVIATIONS.md D8): MP1 averaged over subsample seeds, with a noise-calibrated
persistence threshold on the reference H1 bars.

The frozen MP1 uses one 28-point subsample (seed 0) for both the reference and the current
cloud; the review panel found it depends mainly on that choice (cross-seed correlation 0.35)
and is degenerate where the reference has no or tiny H1 bars.  Here, for each seed s:

* the reference and current clouds are subsampled with seed s (as in the paper, per seed);
* ``mp_raw``: the paper's mixup percentage (bars with lifetime > 1e-10);
* ``mp_thr``: the same, over reference bars whose lifetime exceeds ``tau``, the 95th percentile of
  H1 lifetimes produced by Gaussian random-walk windows under the identical construction
  (a loop "longer than chance"); NaN when no reference bar clears ``tau``.

The signals are the means over seeds (``mp_raw_mean``; ``mp_thr_mean`` over the seeds where it is
defined).  Per-seed columns are kept for diagnostics.

    python -m mixupfin.multiseed --set set_a --series XLF --seeds 20 --jobs 8
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import campaign as C
from .mixup import mixup_triples
from .stress import StressParams, build_reference, embed_and_persist

OUT = C.ROOT / "results_campaign" / "multiseed"


def noise_tau(p: StressParams, n_windows: int = 400, q=(0.95, 0.75), seed: int = 12345) -> dict:
    """Quantiles of H1 lifetimes from random-walk windows, same embedding and subsampling."""
    rng = np.random.default_rng(seed)
    lifetimes = []
    for i in range(n_windows):
        x = np.cumsum(rng.normal(size=p.window))
        dg = embed_and_persist(x, replace(p, subsample_seed=int(rng.integers(1_000_000))))["dgm1"]
        if dg.size:
            lt = dg[:, 1] - dg[:, 0]
            lifetimes.extend(lt[np.isfinite(lt) & (lt > 0)].tolist())
    return {f"q{int(round(x * 100))}": float(np.quantile(lifetimes, x)) for x in q}


def _mp(triples: np.ndarray, eps: float) -> float:
    t = triples.reshape(-1, 3)
    length = t[:, 2] - t[:, 0]
    keep = length > eps
    if not keep.any():
        return np.nan
    return float(np.clip(((t[keep, 2] - t[keep, 1]) / length[keep]).mean(), 0.0, 1.0))


def _chunk(values, ends, p, ref_cloud, tau):
    out = []
    for e in ends:
        cur = embed_and_persist(values[e - p.window: e], p)["cloud"]
        tr = mixup_triples(ref_cloud, cur, p.max_edge_length)
        raw = _mp(tr, 1e-10)
        out.append((0.0 if np.isnan(raw) else raw, _mp(tr, tau["q95"]), _mp(tr, tau["q75"])))
    return out


def series_multiseed(close: pd.Series, p: StressParams, seeds, tau: dict, n_jobs: int,
                     chunk: int = 150) -> tuple[pd.DataFrame, dict]:
    v = close.to_numpy(dtype=float)
    ends = list(range(p.min_history, len(v) + 1))
    idx = pd.DatetimeIndex([close.index[e - 1] for e in ends], name="date")
    cols, meta = {}, {}
    tasks = []
    for s in seeds:
        ps = replace(p, subsample_seed=int(s))
        ref = build_reference(v, ps)
        lt = ref.dgm1[:, 1] - ref.dgm1[:, 0] if ref.dgm1.size else np.zeros(0)
        meta[int(s)] = {"n_ref_bars": int((lt > 1e-10).sum()), "n_ref_bars_above_q95": int((lt > tau["q95"]).sum()),
                        "n_ref_bars_above_q75": int((lt > tau["q75"]).sum()),
                        "max_ref_lifetime": float(lt.max()) if lt.size else 0.0}
        for i in range(0, len(ends), chunk):
            tasks.append((int(s), i, ps, ref.cloud))
    res = Parallel(n_jobs=n_jobs)(delayed(_chunk)(v, ends[i:i + chunk], ps, rc, tau) for s, i, ps, rc in tasks)
    by_seed: dict[int, list] = {}
    for (s, i, _, _), r in zip(tasks, res):
        by_seed.setdefault(s, []).extend(r)
    for s, rows in by_seed.items():
        a = np.asarray(rows, dtype=float)
        cols[f"raw_s{s}"], cols[f"thr_s{s}"], cols[f"thr75_s{s}"] = a[:, 0], a[:, 1], a[:, 2]
    df = pd.DataFrame(cols, index=idx)
    raw = df[[c for c in df if c.startswith("raw_")]]
    thr = df[[c for c in df if c.startswith("thr_")]]
    thr75 = df[[c for c in df if c.startswith("thr75_")]]
    df.insert(0, "n_thr75_defined", thr75.notna().sum(axis=1))
    df.insert(0, "mp_thr75_mean", thr75.mean(axis=1, skipna=True))
    df.insert(0, "n_thr_defined", thr.notna().sum(axis=1))
    df.insert(0, "mp_thr_mean", thr.mean(axis=1, skipna=True))
    df.insert(0, "mp_raw_mean", raw.mean(axis=1))
    return df, meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["set_a", "set_b"], required=True)
    ap.add_argument("--series", required=True, help="key, or an integer index into the set's series list")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args(argv)
    series = C.series_list(a.which)
    s = series[int(a.series)] if a.series.isdigit() else next(x for x in series if x["key"] == a.series)
    out = OUT / a.which / f"{s['key']}.csv"
    if out.exists():
        print("exists", out)
        return
    p = C.params_for(s["crypto"])
    tau_file = OUT / f"tau_{p.tag()}.json"
    if tau_file.exists():
        tau = json.loads(tau_file.read_text())["tau"]
    else:
        tau = noise_tau(p)
        tau_file.parent.mkdir(parents=True, exist_ok=True)
        tau_file.write_text(json.dumps({"config": p.tag(), "tau": tau, "n_windows": 400,
                                        "null": "Gaussian random walk, same embedding/subsampling"}, indent=2))
    close = C.load_ohlc(s, a.which)["Close"]
    df, meta = series_multiseed(close, p, range(a.seeds), tau, a.jobs)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    (out.with_suffix(".json")).write_text(json.dumps({"key": s["key"], "tau": tau, "seeds": meta}, indent=2))
    print(f"[{s['key']}] {len(df)} days, tau {tau}, ref bars above q95 per seed: "
          f"{[m['n_ref_bars_above_q95'] for m in meta.values()]}", flush=True)


if __name__ == "__main__":
    main()
