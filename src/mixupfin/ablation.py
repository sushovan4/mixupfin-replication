"""Component ablation: which part of S(t) does the work?

S(t) = 30-day mean of  w1 * W1(H0)~ + w2 * MP1~ + w3 * dH~  (each term expanding
min-max normalised), with (w1, w2, w3) = (0.45, 0.50, 0.05).  Each variant below
rebuilds the score from the cached raw components with different weights
(renormalised to sum to one) and runs the identical rule, grid, walk-forward,
timing null and indicator regressions.

Because a single component sits at a different level relative to the fixed
thresholds (0.30, 0.60), a variant changes *how much* the strategy is invested
as well as *when*.  Every variant is therefore also run "matched": mapped through
its own full-sample CDF and the full-sample quantile function of the full S(t)
for the same configuration, so that exposure levels are identical and only the
timing differs (a diagnostic, like the rank-matched placebo).

    python -m mixupfin.ablation --asset all --shifts 200
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import sharpe_ratio
from .config import Config
from .data import load_vix
from .indicator import indicator_analysis
from .placebo import ALL, Asset, max_drawdown, metrics, rotate
from .stats import sharpe_difference_test
from .stress import score_components

VARIANTS = {
    "Full S(t)": (0.45, 0.50, 0.05),
    "W1 only": (1.0, 0.0, 0.0),
    "MP1 only": (0.0, 1.0, 0.0),
    "Entropy only": (0.0, 0.0, 1.0),
    "Without MP1": (0.45, 0.0, 0.05),
    "Without W1": (0.0, 0.50, 0.05),
}
SHIFT_VARIANTS = ("W1 only", "MP1 only")


def _norm(w):
    w = np.asarray(w, dtype=float)
    return tuple(w / w.sum())


def match_to(x: pd.Series, target: pd.Series) -> pd.Series:
    """Map x through its full-sample CDF and target's full-sample quantile function."""
    v = x.dropna()
    q = np.quantile(np.sort(target.dropna().to_numpy()), v.rank(pct=True).to_numpy())
    return pd.Series(q, index=v.index).reindex(x.index)


def _wf_stats(A: Asset, scores: dict) -> dict:
    R, _ = A.matrix(scores)
    wf = A.walkforward(R)
    return {"R": R, "wf": wf}


def _shift_wf(A: Asset, scores: dict, k: int) -> float:
    R, _ = A.matrix({c: rotate(s, k) for c, s in scores.items()})
    return sharpe_ratio(A.walkforward(R).to_numpy(), A.ppy)


def run_asset(key: str, results: Path, cfg: Config, n_shifts: int, seed: int, jobs: int) -> tuple:
    A = Asset(key, results, cfg)
    a = cfg.assets[key]
    cache = results / key / "cache"
    comps = {c: pd.read_csv(cache / f"components_{c}_T{cfg.ref_length}_m{cfg.max_points}.csv",
                            index_col=0, parse_dates=True) for c in A.labels}

    scores = {}
    for name, w in VARIANTS.items():
        scores[name] = {c: score_components(comps[c], _norm(w), cfg.smooth_window)["stress"]
                        .reindex(A.prices.index) for c in A.labels}
    # sanity: the full variant reproduces the cached grid stress
    full = scores["Full S(t)"]
    err = max(float((full[c] - A.stress[c]).abs().max()) for c in A.labels)
    if err > 1e-9:
        raise RuntimeError(f"{key}: full score does not reproduce grid_stress ({err:.2e})")

    rows, tests, wf_returns = [], [], {}
    for name in VARIANTS:
        for mode in ("raw", "matched"):
            sc = scores[name] if mode == "raw" else {c: match_to(scores[name][c], full[c]) for c in A.labels}
            if name == "Full S(t)" and mode == "matched":
                continue
            out = _wf_stats(A, sc)
            R, wf = out["R"], out["wf"]
            wf_returns[(name, mode)] = wf
            sh = R.apply(lambda c: sharpe_ratio(c.to_numpy(), A.ppy))
            inv = (A.matrix({A.argmax: sc[A.argmax]})[1][A.argmax] > 0).mean()
            rows.append({"asset": key, "variant": name, "mode": mode,
                         "wf_sharpe": sharpe_ratio(wf.to_numpy(), A.ppy), "wf_max_dd": max_drawdown(wf.to_numpy()),
                         "grid_median_sharpe": float(sh.median()), "grid_max_sharpe": float(sh.max()),
                         "argmax_time_invested": float(inv)})
    base = wf_returns[("Full S(t)", "raw")]
    for (name, mode), r in wf_returns.items():
        if name == "Full S(t)":
            continue
        t = sharpe_difference_test(base, r.reindex(base.index), A.ppy)
        tests.append({"asset": key, "variant": name, "mode": mode, "delta_full_minus_variant": t["delta_ann"],
                      "t": t["t"], "p_two_sided": t["p_two_sided"]})

    # timing null for the single-component variants (raw), walk-forward Sharpe
    rng = np.random.default_rng(seed)
    n_valid = int(A.stress[A.argmax].notna().sum())
    ks = rng.integers(A.ppy, n_valid - A.ppy, size=n_shifts)
    shift_rows = []
    for name in SHIFT_VARIANTS:
        null = np.array(Parallel(n_jobs=jobs)(delayed(_shift_wf)(A, scores[name], int(k)) for k in ks))
        actual = sharpe_ratio(wf_returns[(name, "raw")].to_numpy(), A.ppy)
        shift_rows.append({"asset": key, "variant": name, "actual_wf_sharpe": actual,
                           "null_median": float(np.median(null)),
                           "p_value": float((1 + np.sum(null >= actual)) / (1 + len(null))), "n_shifts": n_shifts})

    # indicator: forward 21-day log realised volatility, configured (paper) configuration
    conf = f"w{a.window}_d{a.dimension}_t{a.delay}"
    vix = load_vix(cfg, a)
    extra = pd.DataFrame({"log_vix": np.log(vix)}) if vix is not None else None
    ind_rows = []
    for name in VARIANTS:
        res = indicator_analysis(A.prices, scores[name][conf].dropna(), A.ppy, (21,), extra,
                                 cfg.ind_burn_in, cfg.ind_crash_quantile)
        reg = res["regressions"]
        r = reg[(reg.target == "fwd_log_rv") & (reg.spec == "stress + controls")].iloc[0]
        o = res["oos"][res["oos"].target == "fwd_log_rv"].iloc[0]
        ind_rows.append({"asset": key, "variant": name, "config": conf, "t_stress": r.t_stress,
                         "delta_adj_r2": r.delta_adj_r2_vs_controls, "r2_oos": o.r2_oos, "cw_p": o.cw_p})

    print(f"[{key}] done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(shift_rows), pd.DataFrame(ind_rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--asset", default="all")
    p.add_argument("--results", default="results_pegasus/results")
    p.add_argument("--shifts", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args(argv)
    cfg = Config()
    keys = ALL if args.asset == "all" else args.asset.split(",")
    res = Path(args.results)
    outs = [run_asset(k, res, cfg, args.shifts, args.seed, args.jobs) for k in keys]
    s = res / "summary"
    tag = "" if args.asset == "all" else "_" + "_".join(keys)
    for i, name in enumerate(("ablation", "ablation_tests", "ablation_shift", "ablation_indicator")):
        pd.concat([o[i] for o in outs]).to_csv(s / f"cross_asset_{name}{tag}.csv", index=False)
    print("wrote", s / f"cross_asset_ablation*{tag}.csv")


if __name__ == "__main__":
    main()
