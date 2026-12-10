"""Exploratory (DEVIATIONS.md D8): are the reference loops longer than noise loops?

Replaces the random-walk null of ``mixupfin.multiseed.noise_tau``, which passed a Gaussian random
walk *in levels* through the price transform (shift by x - min + 1, log, z-score) and so did not
produce the null it described. Here every null is a positive price path, so the transform's log
recovers the intended log-price process exactly.

Nulls
-----
* ``logrw``   -- Gaussian random walk in log prices (the z-score removes the step size);
* ``permute`` -- per series: the log returns of the series' own reference window in random order
  (same drift, same return distribution, same end points; temporal order destroyed).

For each series and null we compare the reference cloud, under the 20 subsample seeds 0..19 used by
``mixupfin.multiseed``, with the same statistic on simulated windows:
* ``med_max``   -- median over seeds of the longest H1 lifetime;
* ``none_q95``  -- no seed has an H1 bar above the null's 95th percentile of single-window lifetimes.
Outputs (results_campaign/noise_null/<set>/): ``thresholds.json`` (lifetime quantiles of the logrw
null per configuration), ``per_series.csv`` (observed statistics, lower- and upper-tail p-values of
``med_max`` and the null probability of ``none_q95``) and ``summary.csv`` (observed and expected
counts per group).

    python -m mixupfin.noise_null --set set_a [--sims 500] [--jobs 6]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import campaign as C
from .stress import StressParams, build_reference, embed_and_persist

SEEDS = range(20)
OUT = C.OUT / "noise_null"


def logrw_prices(n: int, rng: np.random.Generator) -> np.ndarray:
    return 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rng.normal(0.0, 0.02, n - 1))]))


def permuted_prices(ref_prices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = np.diff(np.log(ref_prices))
    return ref_prices[0] * np.exp(np.concatenate([[0.0], np.cumsum(rng.permutation(r))]))


def _lifetimes(x: np.ndarray, p: StressParams) -> np.ndarray:
    dg = embed_and_persist(x, p)["dgm1"]
    if not dg.size:
        return np.zeros(0)
    lt = dg[:, 1] - dg[:, 0]
    return lt[np.isfinite(lt) & (lt > 1e-10)]


def seed_maxima(x: np.ndarray, p: StressParams) -> np.ndarray:
    """Longest H1 lifetime of one window under each subsample seed (0 if no bar)."""
    out = []
    for s in SEEDS:
        lt = _lifetimes(x, replace(p, subsample_seed=int(s)))
        out.append(lt.max() if lt.size else 0.0)
    return np.asarray(out)


def lifetime_quantiles(p: StressParams, n: int, seed: int, q=(0.95, 0.75)) -> dict:
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(n):
        x = logrw_prices(p.window, rng)
        pool.extend(_lifetimes(x, replace(p, subsample_seed=int(rng.integers(1_000_000)))).tolist())
    return {f"q{int(round(v * 100))}": float(np.quantile(pool, v)) for v in q}


def _null_draws(kind: str, p: StressParams, ref_prices, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x = logrw_prices(p.window, rng) if kind == "logrw" else permuted_prices(ref_prices, rng)
        rows.append(seed_maxima(x, p))
    return np.asarray(rows)


def run(which: str, sims: int, jobs: int) -> None:
    out = OUT / which
    out.mkdir(parents=True, exist_ok=True)
    series = C.series_list(which)
    params = {c: C.params_for(c) for c in (True, False)}
    thr = {c: lifetime_quantiles(params[c], 4000, 12345) for c in (True, False)}
    (out / "thresholds.json").write_text(json.dumps(
        {params[c].tag(): {"null": "logrw", "n_windows": 4000, **thr[c]} for c in (True, False)}, indent=2))
    print("thresholds", thr, flush=True)

    # one logrw null per configuration, shared by all series of that group
    logrw = {c: np.vstack(Parallel(n_jobs=jobs)(delayed(_null_draws)("logrw", params[c], None, sims // jobs + 1, 1000 + k)
                                                for k in range(jobs)))[:sims] for c in (True, False)}

    def one(i, s):
        p = params[s["crypto"]]
        v = C.load_ohlc(s, which)["Close"].to_numpy(dtype=float)
        mid = (p.ref_length + 1) // 2
        ref_prices = v[mid: mid + p.window]
        assert len(build_reference(v, p).cloud) and len(ref_prices) == p.window
        obs = seed_maxima(ref_prices, p)
        q95 = thr[s["crypto"]]["q95"]
        row = {"series": s["key"], "crypto": s["crypto"], "obs_med_max": float(np.median(obs)),
               "obs_none_q95": bool((obs <= q95).all()), "obs_share_q95": float((obs > q95).mean())}
        perm = _null_draws("permute", p, ref_prices, sims, 5000 + i)
        for name, draws in (("logrw", logrw[s["crypto"]]), ("permute", perm)):
            med = np.median(draws, axis=1)
            row[f"{name}_med_max"] = float(np.median(med))
            row[f"{name}_med_q05"], row[f"{name}_med_q95"] = (float(v) for v in np.quantile(med, [0.05, 0.95]))
            row[f"{name}_p_lower"] = float((1 + (med <= row["obs_med_max"]).sum()) / (1 + len(med)))
            row[f"{name}_p_upper"] = float((1 + (med >= row["obs_med_max"]).sum()) / (1 + len(med)))
            row[f"{name}_prob_none_q95"] = float((draws <= q95).all(axis=1).mean())
        return row

    rows = Parallel(n_jobs=jobs)(delayed(one)(i, s) for i, s in enumerate(series))
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_series.csv", index=False)
    summ = []
    for grp, gname in ((True, "crypto"), (False, "non-crypto")):
        d = df[df.crypto == grp]
        r = {"group": gname, "n": len(d), "obs_none_q95": int(d.obs_none_q95.sum()),
             "obs_med_max_median": float(d.obs_med_max.median())}
        for name in ("logrw", "permute"):
            r[f"{name}_expected_none_q95"] = float(d[f"{name}_prob_none_q95"].sum())
            r[f"{name}_n_lower_p05"] = int((d[f"{name}_p_lower"] < 0.05).sum())
            r[f"{name}_n_upper_p05"] = int((d[f"{name}_p_upper"] < 0.05).sum())
        summ.append(r)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print("wrote", out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["set_a", "set_b"], required=True)
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    run(a.which, a.sims, a.jobs)


if __name__ == "__main__":
    main()
