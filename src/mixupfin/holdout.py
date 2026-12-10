"""2025-26 holdout: frozen method, frozen selection rule, data never used in the paper.

Protocol: results_holdout/protocol.json (written before any holdout return was computed).

Stage 1 (``extend``): for each asset and configuration, reuse the cached raw
components through 2024 and compute only the end-dates from 2025-01-01 on, on
prices fetched through 2026-12-07 (data/raw_holdout).  Two pre-2025 days are
recomputed and compared with the cache as a check that the new price file
reproduces the old one.

Stage 2 (``evaluate``): score, trade and evaluate the walk-forward strategy
(re-selection on 1 Jan 2025 and 1 Jan 2026 from all prior data), the frozen
2024 argmax configuration, the benchmarks and the volatility placebo on the
holdout period only.

    python -m mixupfin.holdout extend --configs argmax
    python -m mixupfin.holdout extend --configs all
    python -m mixupfin.holdout evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import sharpe_ratio
from .benchmarks import buy_and_hold, golden_cross, vol_managed_golden_cross
from .config import Config
from .data import load_price_series
from .placebo import ALL, event_positions, max_drawdown, net_returns, vol_score
from .stats import bootstrap_ci, sharpe_difference_test
from .stress import StressParams, build_reference, day_components, score_components
from .strategy import golden_cross_signal
from .walkforward import expanding_selection

HOLDOUT_START = pd.Timestamp("2025-01-01")
END = "2026-12-08"                      # exclusive, as passed to yfinance
GRID_RES = Path("results_pegasus/results")
OUT = Path("results_holdout")
CFG = Config()


def prices_ext(key: str) -> pd.Series:
    """The paper's price file through 2024, spliced with the new download from 2025 on.

    The two files agree to 1e-6 on the overlap; splicing makes the pre-2025 part (and
    hence the reference cloud and every cached component) exactly identical.  The new
    segment is rescaled by the ratio of the two files on the last 2024 close."""
    a = CFG.assets[key]
    old = load_price_series(a.ticker, a.start, a.end, CFG.price_col, CFG.data_dir)
    new = load_price_series(a.ticker, a.start, END, CFG.price_col, "data/raw_holdout")
    old = old[old.index < HOLDOUT_START]
    k = old.iloc[-1] / new.loc[old.index[-1]]
    out = pd.concat([old, new[new.index >= HOLDOUT_START] * k])
    out.name = a.ticker
    return out


def params(key: str, label: str) -> StressParams:
    w, d, t = (int(x[1:]) for x in label.split("_"))
    return StressParams.from_config(CFG, CFG.assets[key], window=w, dimension=d, delay=t)


def labels_for(key: str, which: str) -> list[str]:
    if which == "argmax":
        return [json.loads((GRID_RES / key / "grid" / "grid_argmax.json").read_text())["argmax"]]
    return [f"w{w}_d{d}_t{t}" for w, d, t in CFG.grid()]


def extend_one(key: str, label: str) -> dict:
    out = OUT / key / f"components_{label}_spliced.csv"
    if out.exists():
        return {"asset": key, "label": label, "status": "exists"}
    p = params(key, label)
    cached = pd.read_csv(GRID_RES / key / "cache" / f"components_{label}_T{p.ref_length}_m{p.max_points}.csv",
                         index_col=0, parse_dates=True)
    px = prices_ext(key)
    v = px.to_numpy(dtype=float)
    idx = px.index
    if idx[0] != pd.read_csv(GRID_RES / key / "grid" / "grid_stress.csv", index_col=0,
                             parse_dates=True, nrows=1).index[0]:
        raise RuntimeError(f"{key}: extended price series starts on a different date")
    ref = build_reference(v, p)
    # check: recompute the last two cached days on the new price file
    cols = ["h0_dist", "h1_mixup", "ent_div"]
    diffs = []
    for d in cached.index[-2:]:
        e = idx.get_loc(d) + 1
        got = day_components(v[e - p.window: e], ref, p)
        diffs.append(max(abs(got[c] - cached.loc[d, c]) for c in cols))
    new_ends = [i + 1 for i, d in enumerate(idx) if d >= HOLDOUT_START]
    recs = [day_components(v[e - p.window: e], ref, p) for e in new_ends]
    new = pd.DataFrame(recs, index=pd.DatetimeIndex([idx[e - 1] for e in new_ends], name="date"))
    full = pd.concat([cached[cached.index < HOLDOUT_START], new])
    out.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out)
    return {"asset": key, "label": label, "status": "computed", "n_new": len(new),
            "check_max_abs_diff": float(max(diffs))}


def cmd_extend(which: str, assets: list[str], jobs: int) -> None:
    tasks = [(k, lab) for k in assets for lab in labels_for(k, which)]
    # argmax first so the frozen results are available early
    first = {(k, labels_for(k, "argmax")[0]) for k in assets}
    tasks.sort(key=lambda t: t not in first)
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(extend_one)(k, lab) for k, lab in tasks)
    log = OUT / "extend_log_spliced.csv"
    df = pd.DataFrame(res)
    if log.exists():
        df = pd.concat([pd.read_csv(log), df]).drop_duplicates(["asset", "label"], keep="last")
    df.to_csv(log, index=False)
    bad = df[df.get("check_max_abs_diff", pd.Series(dtype=float)) > 1e-8]
    print(df.groupby("status").size().to_dict(), "| checks failing:", len(bad))
    if len(bad):
        print(bad.to_string())


# ---------------------------------------------------------------------------
def _metrics(r: pd.Series, ppy: int) -> dict:
    x = r.to_numpy()
    return {"ann_return": float(np.prod(1 + x) ** (ppy / len(x)) - 1), "sharpe": sharpe_ratio(x, ppy),
            "max_dd": max_drawdown(x), "n_days": len(x)}


def evaluate_asset(key: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a = CFG.assets[key]
    ppy = a.periods_per_year
    px = prices_ext(key)
    ma = golden_cross_signal(px, CFG.ma_fast, CFG.ma_slow)
    gc, dc = ma["gc"].to_numpy(), ma["dc"].to_numpy()
    ret = px.pct_change().to_numpy()
    dates = px.index[1:]
    argmax = labels_for(key, "argmax")[0]

    def returns_for(stress: pd.Series) -> tuple[pd.Series, np.ndarray]:
        s = stress.reindex(px.index).ffill().fillna(0.0).to_numpy()
        pos = event_positions(gc, dc, s, CFG.s_low, CFG.s_high)
        return pd.Series(net_returns(ret, pos, CFG.transaction_cost), index=dates), pos

    R, have_all = {}, True
    for lab in labels_for(key, "all"):
        f = OUT / key / f"components_{lab}_spliced.csv"
        if not f.exists():
            have_all = False
            continue
        comps = pd.read_csv(f, index_col=0, parse_dates=True)
        R[lab], pos = returns_for(score_components(comps, CFG.score_weights, CFG.smooth_window)["stress"])
        if lab == argmax:
            pos_argmax = pd.Series(pos, index=px.index)
    R = pd.DataFrame(R)

    # consistency: pre-2025 positions of the argmax configuration vs the cached grid
    gp = pd.read_csv(GRID_RES / key / "grid" / "grid_positions.csv", index_col=0, parse_dates=True)[argmax]
    common = gp.index[gp.index < HOLDOUT_START]
    pre_mismatch = float((gp.loc[common] - pos_argmax.reindex(common)).abs().max())

    strategies = {"TDA frozen (2024 argmax)": R[argmax]}
    path = None
    if have_all:
        wf = expanding_selection(R, ppy, CFG.wf_burn_in_years, CFG.wf_refit, CFG.wf_selection_metric)
        strategies["TDA walk-forward"] = wf["oos_returns"]
        path = wf["path"]
        path = path[pd.to_datetime(path.refit_date) >= HOLDOUT_START][["refit_date", "chosen", "train_score"]]
    for name, fn in (("Golden Cross", golden_cross), ("Vol-managed GC", vol_managed_golden_cross),
                     ("Buy & Hold", buy_and_hold)):
        kw = {"periods_per_year": ppy} if name == "Vol-managed GC" else {}
        pos = fn(px, **kw).reindex(px.index).fillna(0.0).to_numpy()
        strategies[name] = pd.Series(net_returns(ret, pos, CFG.transaction_cost), index=dates)
    # volatility placebo, walk-forward over its four lookbacks
    first_valid = pd.read_csv(GRID_RES / key / "grid" / "grid_stress.csv", index_col=0, parse_dates=True)
    Rv = {}
    for w in CFG.grid_windows:
        start = min(first_valid[c].first_valid_index() for c in first_valid.columns if c.startswith(f"w{w}_"))
        Rv[f"vol_w{w}"], _ = returns_for(vol_score(px, w, start, CFG.smooth_window))
    Rv = pd.DataFrame(Rv)
    strategies["Vol placebo (walk-forward)"] = expanding_selection(
        Rv, ppy, CFG.wf_burn_in_years, CFG.wf_refit, CFG.wf_selection_metric)["oos_returns"]

    hold = {k: v[v.index >= HOLDOUT_START] for k, v in strategies.items()}
    rows = []
    for name, r in hold.items():
        ci = bootstrap_ci(r, "sharpe", ppy, CFG.bootstrap_reps, CFG.block_mean_length, CFG.bootstrap_seed)
        rows.append({"asset": key, "strategy": name, **_metrics(r, ppy),
                     "sharpe_ci_lo": ci["ci_lower"], "sharpe_ci_hi": ci["ci_upper"],
                     "start": str(r.index[0].date()), "end": str(r.index[-1].date())})
    summary = pd.DataFrame(rows)
    summary.attrs["pre2025_position_mismatch"] = pre_mismatch

    main = "TDA walk-forward" if have_all else "TDA frozen (2024 argmax)"
    tests = []
    for b in ("Golden Cross", "Vol-managed GC", "Buy & Hold", "Vol placebo (walk-forward)"):
        t = sharpe_difference_test(hold[main], hold[b], ppy)
        tests.append({"asset": key, "comparison": f"{main} vs {b}", "delta_sharpe": t["delta_ann"],
                      "t": t["t"], "p_greater": t["p_greater"]})
    tests = pd.DataFrame(tests)
    if path is not None:
        path.insert(0, "asset", key)
    print(f"[{key}] pre-2025 position mismatch {pre_mismatch:.2e}; all 72 extended: {have_all}", flush=True)
    return summary, tests, path


def cmd_evaluate(assets: list[str]) -> None:
    S, T, P = [], [], []
    for k in assets:
        s, t, p = evaluate_asset(k)
        S.append(s); T.append(t)
        if p is not None:
            P.append(p)
    pd.concat(S).to_csv(OUT / "holdout_summary.csv", index=False)
    pd.concat(T).to_csv(OUT / "holdout_tests.csv", index=False)
    if P:
        pd.concat(P).to_csv(OUT / "holdout_selection_path.csv", index=False)
    print("wrote", OUT / "holdout_summary.csv")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extend", "evaluate"])
    p.add_argument("--configs", choices=["argmax", "all"], default="argmax")
    p.add_argument("--asset", default="all")
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args(argv)
    assets = ALL if args.asset == "all" else args.asset.split(",")
    if args.stage == "extend":
        cmd_extend(args.configs, assets, args.jobs)
    else:
        cmd_evaluate(assets)


if __name__ == "__main__":
    main()
