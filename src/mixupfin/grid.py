"""The (w, d, tau) grid: compute each configuration's causal stress series once,
cache it, and derive positions, metrics and the T x K matrices that the
walk-forward and data-snooping tests consume."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from .backtest import run_backtest
from .config import AssetConfig, Config
from .strategy import positions as make_positions
from .stress import StressParams, compute_components, score_components

log = logging.getLogger(__name__)


def config_label(window: int, dimension: int, delay: int) -> str:
    return f"w{window}_d{dimension}_t{delay}"


def parse_label(label: str) -> tuple[int, int, int]:
    w, d, t = label.split("_")
    return int(w[1:]), int(d[1:]), int(t[1:])


@dataclass
class GridResult:
    metrics: pd.DataFrame        # one row per configuration
    positions: pd.DataFrame      # T x K
    stress: pd.DataFrame         # T x K (NaN before the stress is defined)


def components_cached(prices: pd.Series, p: StressParams, cache_dir: Path | None,
                      n_jobs: int = 1, verbose: bool = False) -> pd.DataFrame:
    """Compute raw components, or load them if this configuration is cached."""
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"components_{p.tag()}_T{p.ref_length}_m{p.max_points}.csv"
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if len(df) == len(prices) - p.min_history + 1 and df.index[-1] == prices.index[-1]:
                df.attrs["params"] = p
                return df
    df = compute_components(prices, p, n_jobs=n_jobs, verbose=verbose)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
    return df


def evaluate_config(prices: pd.Series, cfg: Config, asset: AssetConfig, p: StressParams,
                    cache_dir: Path | None, n_jobs: int = 1) -> dict:
    comps = components_cached(prices, p, cache_dir, n_jobs=n_jobs)
    scored = score_components(comps, cfg.score_weights, cfg.smooth_window)
    pos = make_positions(prices, scored["stress"], cfg.ma_fast, cfg.ma_slow,
                         cfg.s_low, cfg.s_high, rule=cfg.entry_rule)
    res = run_backtest(prices, pos["position"], cfg.transaction_cost, cfg.risk_free_rate,
                       asset.periods_per_year, name=p.tag())
    keep = ("ann_return", "sharpe", "sortino", "max_dd", "calmar", "volatility",
            "n_round_trips", "n_signals", "turnover", "time_invested", "avg_exposure")
    return {"label": p.tag(), "window": p.window, "dimension": p.dimension, "delay": p.delay,
            **{k: res[k] for k in keep}, "n_suppressed_gc": pos.attrs["n_suppressed_gc"],
            "_position": pos["position"], "_stress": scored["stress"]}


def _safe_eval(prices, cfg, asset, p, cache_dir):
    try:
        return evaluate_config(prices, cfg, asset, p, cache_dir, n_jobs=1)
    except Exception as exc:                            # pragma: no cover
        log.warning("config %s failed: %s", p.tag(), exc)
        return {"label": p.tag(), "window": p.window, "dimension": p.dimension,
                "delay": p.delay, "error": str(exc)}


def run_grid(prices: pd.Series, cfg: Config, asset: AssetConfig, cache_dir: Path | None,
             n_jobs: int = -1, verbose: bool = True) -> GridResult:
    params = [StressParams.from_config(cfg, asset, window=w, dimension=d, delay=t)
              for w, d, t in cfg.grid()]
    log.info("[%s] grid: %d configurations", asset.ticker, len(params))
    rows = Parallel(n_jobs=n_jobs, backend="loky", verbose=5 if verbose else 0)(
        delayed(_safe_eval)(prices, cfg, asset, p, cache_dir) for p in params)
    ok = [r for r in rows if "_position" in r]
    pos = pd.DataFrame({r["label"]: r["_position"] for r in ok})
    stress = pd.DataFrame({r["label"]: r["_stress"] for r in ok}).reindex(prices.index)
    metrics = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return GridResult(metrics, pos, stress)


def save_grid(res: GridResult, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.metrics.to_csv(out_dir / "grid_search.csv", index=False)
    res.positions.to_csv(out_dir / "grid_positions.csv")
    res.stress.to_csv(out_dir / "grid_stress.csv")


def load_grid(out_dir: Path) -> GridResult:
    out_dir = Path(out_dir)
    return GridResult(
        pd.read_csv(out_dir / "grid_search.csv"),
        pd.read_csv(out_dir / "grid_positions.csv", index_col=0, parse_dates=True),
        pd.read_csv(out_dir / "grid_stress.csv", index_col=0, parse_dates=True),
    )


def argmax_report(res: GridResult, asset: AssetConfig) -> dict:
    ok = res.metrics.dropna(subset=["sharpe"]) if "sharpe" in res.metrics else res.metrics
    best = ok.loc[ok["sharpe"].idxmax()]
    configured = config_label(asset.window, asset.dimension, asset.delay)
    return {"argmax": str(best["label"]), "argmax_sharpe": float(best["sharpe"]),
            "configured": configured,
            "configured_sharpe": float(ok.loc[ok["label"] == configured, "sharpe"].iloc[0])
            if (ok["label"] == configured).any() else float("nan"),
            "matches": str(best["label"]) == configured,
            "grid_mean_sharpe": float(ok["sharpe"].mean()),
            "grid_median_sharpe": float(ok["sharpe"].median()),
            "grid_min_sharpe": float(ok["sharpe"].min()), "n_configs": int(len(ok))}
