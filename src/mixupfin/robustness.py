"""Robustness sweeps: reference window, current window, weights, thresholds."""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import run_backtest
from .benchmarks import golden_cross
from .config import AssetConfig, Config
from .grid import components_cached
from .strategy import positions as make_positions
from .stress import StressParams, score_components

KEEP = ("ann_return", "sharpe", "sortino", "max_dd", "calmar", "n_round_trips")


def _evaluate(prices, cfg, asset, p: StressParams, cache_dir, label: str, **extra) -> dict:
    rec = {"sweep": label, "window": p.window, "ref_length": p.ref_length, **extra}
    try:
        comps = components_cached(prices, p, cache_dir)
        scored = score_components(comps, cfg.score_weights, cfg.smooth_window)
        pos = make_positions(prices, scored["stress"], cfg.ma_fast, cfg.ma_slow,
                             cfg.s_low, cfg.s_high, rule=cfg.entry_rule)
        res = run_backtest(prices, pos["position"], cfg.transaction_cost,
                           cfg.risk_free_rate, asset.periods_per_year)
        rec.update({k: res[k] for k in KEEP})
        rec["error"] = None
    except Exception as exc:                            # pragma: no cover
        rec.update({k: np.nan for k in KEEP})
        rec["error"] = str(exc)
    return rec


def reference_window_sweep(prices, cfg, asset, cache_dir=None, n_jobs=-1) -> pd.DataFrame:
    rows = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_evaluate)(prices, cfg, asset,
                           StressParams.from_config(cfg, asset, ref_length=T), cache_dir,
                           "reference_window")
        for T in cfg.rob_ref_lengths)
    return pd.DataFrame(rows)


def current_window_sweep(prices, cfg, asset, cache_dir=None, n_jobs=-1) -> pd.DataFrame:
    rows = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_evaluate)(prices, cfg, asset,
                           StressParams.from_config(cfg, asset, window=w), cache_dir,
                           "current_window")
        for w in cfg.rob_windows)
    return pd.DataFrame(rows)


def weight_sweep(prices, cfg, asset, components: pd.DataFrame) -> pd.DataFrame:
    base = np.array(cfg.score_weights, dtype=float)
    mults = (1 - cfg.rob_weight_pct, 1.0, 1 + cfg.rob_weight_pct)
    rows = []
    for m in product(mults, mults, mults):
        w = base * np.array(m)
        w = w / w.sum()
        scored = score_components(components, tuple(w), cfg.smooth_window)
        pos = make_positions(prices, scored["stress"], cfg.ma_fast, cfg.ma_slow,
                             cfg.s_low, cfg.s_high, rule=cfg.entry_rule)
        res = run_backtest(prices, pos["position"], cfg.transaction_cost,
                           cfg.risk_free_rate, asset.periods_per_year)
        rows.append({"sweep": "weights", "w_h0": round(float(w[0]), 4),
                     "w_mp1": round(float(w[1]), 4), "w_ent": round(float(w[2]), 4),
                     "mult_h0": m[0], "mult_mp1": m[1], "mult_ent": m[2],
                     **{k: res[k] for k in KEEP}})
    return pd.DataFrame(rows)


def threshold_sweep(prices, cfg, asset, components: pd.DataFrame) -> pd.DataFrame:
    scored = score_components(components, cfg.score_weights, cfg.smooth_window)
    gc = run_backtest(prices, golden_cross(prices, cfg.ma_fast, cfg.ma_slow),
                      cfg.transaction_cost, cfg.risk_free_rate, asset.periods_per_year)
    rows = []
    for lo, hi in product(cfg.rob_theta_lo, cfg.rob_theta_hi):
        if hi <= lo:
            continue
        pos = make_positions(prices, scored["stress"], cfg.ma_fast, cfg.ma_slow, lo, hi,
                             rule=cfg.entry_rule)
        res = run_backtest(prices, pos["position"], cfg.transaction_cost,
                           cfg.risk_free_rate, asset.periods_per_year)
        rows.append({"sweep": "thresholds", "theta_lo": lo, "theta_hi": hi,
                     **{k: res[k] for k in KEEP}, "gc_sharpe": gc["sharpe"],
                     "beats_gc": bool(res["sharpe"] > gc["sharpe"])})
    return pd.DataFrame(rows)


def run_all(prices, cfg, asset, components, cache_dir=None, n_jobs=-1) -> dict:
    ref = reference_window_sweep(prices, cfg, asset, cache_dir, n_jobs)
    win = current_window_sweep(prices, cfg, asset, cache_dir, n_jobs)
    wts = weight_sweep(prices, cfg, asset, components)
    thr = threshold_sweep(prices, cfg, asset, components)
    base = float(wts.loc[(wts["mult_h0"] == 1.0) & (wts["mult_mp1"] == 1.0) &
                         (wts["mult_ent"] == 1.0), "sharpe"].iloc[0])
    summary = {
        "asset": asset.ticker, "baseline_sharpe": round(base, 4),
        "ref_window_sharpe_range": [round(float(ref["sharpe"].min()), 4),
                                    round(float(ref["sharpe"].max()), 4)],
        "current_window_sharpe_range": [round(float(win["sharpe"].min()), 4),
                                        round(float(win["sharpe"].max()), 4)],
        "weight_perturbation_max_abs_sharpe_change":
            round(float((wts["sharpe"] - base).abs().max()), 4),
        "threshold_grid_n": int(len(thr)),
        "threshold_grid_frac_beating_gc": round(float(thr["beats_gc"].mean()), 4),
        "threshold_grid_sharpe_range": [round(float(thr["sharpe"].min()), 4),
                                        round(float(thr["sharpe"].max()), 4)],
    }
    return {"reference_window": ref, "current_window": win, "weights": wts,
            "thresholds": thr, "summary": summary}
