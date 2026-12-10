"""Stage drivers.  Each stage writes its tables and figures under
results/<asset>/ and returns what later stages need."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import benchmarks, plots, report, robustness
from .backtest import metrics_table, performance_metrics, run_backtest
from .config import AssetConfig, Config, smoke_config
from .data import load_vix, synthetic_price_series
from .grid import GridResult, argmax_report, components_cached, config_label, load_grid, run_grid, save_grid
from .stats import (alpha_test, bootstrap_ci, bootstrap_sharpe_difference, holm_bonferroni,
                    mean_difference_test, performance_differentials, reality_check_spa,
                    sharpe_difference_test)
from .strategy import positions as make_positions
from .stress import StressParams, score_components
from .walkforward import config_dispersion, expanding_selection, net_return_matrix, split_sample

log = logging.getLogger(__name__)
MAIN = "TDA Stress GC"
BENCH = ("Golden Cross", "Vol-managed GC", "Buy & Hold")


def out(cfg: Config, asset_key: str, kind: str) -> Path:
    p = Path(cfg.results_dir) / asset_key / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ---------------------------------------------------------------------------
def stage_backtest(prices: pd.Series, cfg: Config, asset: AssetConfig, n_jobs: int = -1,
                   make_plots: bool = True) -> dict:
    p = StressParams.from_config(cfg, asset)
    log.info("[%s] stress components %s (ref_length=%d, max_points=%d)",
             asset.ticker, p.tag(), p.ref_length, p.max_points)
    comps = components_cached(prices, p, out(cfg, asset.key, "cache"), n_jobs=n_jobs, verbose=True)
    scored = score_components(comps, cfg.score_weights, cfg.smooth_window)
    pos = make_positions(prices, scored["stress"], cfg.ma_fast, cfg.ma_slow, cfg.s_low, cfg.s_high,
                         rule=cfg.entry_rule)
    ppy = asset.periods_per_year
    results = {MAIN: run_backtest(prices, pos["position"], cfg.transaction_cost,
                                  cfg.risk_free_rate, ppy, MAIN)}
    for name, bpos in benchmarks.run_all(prices, cfg.ma_fast, cfg.ma_slow, ppy).items():
        results[name] = run_backtest(prices, bpos, cfg.transaction_cost, cfg.risk_free_rate, ppy, name)
    table = metrics_table(results)

    cost_rows = []
    for c in cfg.cost_grid:
        for name, series in ((MAIN, pos["position"]),
                             ("Golden Cross", benchmarks.golden_cross(prices, cfg.ma_fast, cfg.ma_slow)),
                             ("Vol-managed GC", benchmarks.vol_managed_golden_cross(
                                 prices, cfg.ma_fast, cfg.ma_slow, periods_per_year=ppy)),
                             ("Buy & Hold", benchmarks.buy_and_hold(prices))):
            r = run_backtest(prices, series, c, cfg.risk_free_rate, ppy, name)
            cost_rows.append({"cost_bps": c * 1e4, "strategy": name,
                              **{k: r[k] for k in ("ann_return", "sharpe", "max_dd", "calmar", "turnover")}})
    cost_df = pd.DataFrame(cost_rows)

    tables = out(cfg, asset.key, "tables")
    scored.to_csv(tables / "stress_scores.csv")
    pos.to_csv(tables / "positions.csv")
    table.to_csv(tables / "strategy_comparison.csv")
    cost_df.to_csv(tables / "cost_sensitivity.csv", index=False)
    _json(tables / "backtest_meta.json", {
        "asset": asset.key, "ticker": asset.ticker, "params": p.tag(), "entry_rule": cfg.entry_rule,
        "sample": [str(prices.index[0].date()), str(prices.index[-1].date())], "n_obs": int(len(prices)),
        "reference_window": list(comps.attrs.get("reference", ())),
        "n_suppressed_gc": pos.attrs["n_suppressed_gc"], "periods_per_year": ppy})
    log.info("\n=== %s full sample (cost %.0f bps) ===\n%s", asset.ticker, cfg.transaction_cost * 1e4,
             table[["ann_return", "sharpe", "sortino", "max_dd", "calmar", "n_round_trips",
                    "turnover"]].round(3).to_string())

    if make_plots:
        figs = out(cfg, asset.key, "figures")
        rets = {k: v["returns"] for k, v in results.items()}
        plots.price_stress(prices, scored["stress"], pos, cfg.s_low, cfg.s_high, asset.ticker,
                           figs / "fig_price_stress.png")
        plots.cumulative_wealth(rets, figs / "fig_cumulative_wealth.png")
        plots.drawdown(rets, figs / "fig_drawdown.png")
    return {"params": p, "components": comps, "scored": scored, "positions": pos,
            "results": results, "table": table, "cost_table": cost_df}


# ---------------------------------------------------------------------------
def stage_grid(prices: pd.Series, cfg: Config, asset: AssetConfig, n_jobs: int = -1,
               make_plots: bool = True) -> GridResult:
    res = run_grid(prices, cfg, asset, out(cfg, asset.key, "cache"), n_jobs=n_jobs)
    gdir = out(cfg, asset.key, "grid")
    save_grid(res, gdir)
    rep = argmax_report(res, asset)
    _json(gdir / "grid_argmax.json", rep)
    log.info("[%s] grid argmax %s (Sharpe %.3f); configured %s (Sharpe %.3f); grid median %.3f",
             asset.ticker, rep["argmax"], rep["argmax_sharpe"], rep["configured"],
             rep["configured_sharpe"], rep["grid_median_sharpe"])
    if not rep["matches"]:
        log.warning("[%s] grid argmax differs from the configured parameters.", asset.ticker)
    if make_plots:
        figs = out(cfg, asset.key, "figures")
        for metric in ("sharpe", "ann_return", "sortino", "max_dd", "calmar"):
            plots.grid_heatmaps(res.metrics, metric, figs / f"fig_grid_{metric}.png",
                                highlight=(asset.window, asset.dimension, asset.delay))
    return res


def grid_or_load(prices, cfg, asset, n_jobs=-1) -> GridResult:
    gdir = Path(cfg.results_dir) / asset.key / "grid"
    if (gdir / "grid_positions.csv").exists():
        res = load_grid(gdir)
        if len(res.positions) == len(prices) and len(res.metrics) == len(cfg.grid()):
            log.info("[%s] loaded cached grid (%d configs)", asset.ticker, len(res.metrics))
            return res
    return stage_grid(prices, cfg, asset, n_jobs=n_jobs)


# ---------------------------------------------------------------------------
def stage_walkforward(prices: pd.Series, cfg: Config, asset: AssetConfig, grid: GridResult,
                      bt: dict, make_plots: bool = True) -> dict:
    ppy = asset.periods_per_year
    R = net_return_matrix(prices, grid.positions, cfg.transaction_cost)
    wf = expanding_selection(R, ppy, cfg.wf_burn_in_years, cfg.wf_refit, cfg.wf_selection_metric)
    oos = wf["oos_returns"]
    period = oos.index
    paper = config_label(asset.window, asset.dimension, asset.delay)
    series = {"Walk-forward": oos}
    if paper in R.columns:
        series["Paper config (in-sample)"] = R.loc[period, paper]
    for b in BENCH:
        series[b] = bt["results"][b]["returns"].reindex(period)
    summary = pd.DataFrame({k: performance_metrics(v, cfg.risk_free_rate, ppy) for k, v in series.items()}).T
    summary["n_round_trips"] = np.nan

    tests = []
    for b in BENCH:
        lw = sharpe_difference_test(oos, series[b], ppy)
        bs = bootstrap_sharpe_difference(oos, series[b], ppy, cfg.bootstrap_reps,
                                         cfg.block_mean_length, cfg.bootstrap_seed)
        md = mean_difference_test(oos, series[b], periods_per_year=ppy)
        al = alpha_test(oos, series[b], periods_per_year=ppy)
        tests += [{"comparison": f"Walk-forward vs {b}", "test": "Alpha on benchmark (HAC)",
                   "statistic": al["t"], "estimate": al["alpha_ann"], **{k: al[k] for k in ("p_greater", "p_two_sided")}},
                  {"comparison": f"Walk-forward vs {b}", "test": "Ledoit-Wolf Sharpe (HAC)",
                   "statistic": lw["t"], "estimate": lw["delta_ann"], **{k: lw[k] for k in ("p_greater", "p_two_sided")}},
                  {"comparison": f"Walk-forward vs {b}", "test": "Stationary bootstrap Sharpe",
                   "statistic": np.nan, "estimate": bs["delta_ann"], **{k: bs[k] for k in ("p_greater", "p_two_sided")}},
                  {"comparison": f"Walk-forward vs {b}", "test": "HAC mean return",
                   "statistic": md["t"], "estimate": md["mean_diff_ann"], **{k: md[k] for k in ("p_greater", "p_two_sided")}}]
    tests_df = pd.DataFrame(tests)
    ci = bootstrap_ci(oos, "sharpe", ppy, cfg.bootstrap_reps, cfg.block_mean_length, cfg.bootstrap_seed)

    split = split_sample(R, ppy, 0.5, cfg.wf_selection_metric)
    disp = config_dispersion(R, ppy)

    tables = out(cfg, asset.key, "tables")
    wf["path"].to_csv(tables / "walkforward_path.csv", index=False)
    pd.DataFrame(series).to_csv(tables / "walkforward_oos_returns.csv")
    summary.to_csv(tables / "walkforward_summary.csv")
    tests_df.to_csv(tables / "walkforward_tests.csv", index=False)
    disp.to_csv(tables / "grid_dispersion.csv")
    split["scores"].to_csv(tables / "split_sample_scores.csv")
    _json(tables / "walkforward_meta.json", {
        "oos_period": [str(period[0].date()), str(period[-1].date())], "n_refits": wf["n_refits"],
        "burn_in_years": cfg.wf_burn_in_years, "refit": cfg.wf_refit, "metric": cfg.wf_selection_metric,
        "oos_sharpe_ci95": [ci["ci_lower"], ci["ci_upper"]],
        "split_sample": {k: (str(v) if k == "split_date" else v) for k, v in split.items()
                         if k not in ("oos_returns", "scores")},
        "grid_frac_sharpe_above_gc": float((disp["sharpe"] > bt["results"]["Golden Cross"]["sharpe"]).mean()),
        "grid_frac_sharpe_above_bh": float((disp["sharpe"] > bt["results"]["Buy & Hold"]["sharpe"]).mean())})
    log.info("\n=== %s walk-forward OOS %s -> %s (%d refits) ===\n%s\n%s", asset.ticker,
             period[0].date(), period[-1].date(), wf["n_refits"],
             summary[["ann_return", "sharpe", "sortino", "max_dd", "calmar"]].round(3).to_string(),
             tests_df[["comparison", "test", "estimate", "p_greater"]].round(4).to_string(index=False))
    log.info("[%s] split-sample: chosen %s ranks %d/%d in the test half; rank corr %.2f",
             asset.ticker, split["chosen"], split["test_rank_of_chosen"], len(R.columns),
             split["rank_correlation_train_test"])
    if make_plots:
        figs = out(cfg, asset.key, "figures")
        plots.walkforward(series, wf["path"], figs / "fig_walkforward.png", title=f"{asset.ticker}: out-of-sample")
        plots.dispersion(disp, "sharpe", figs / "fig_grid_dispersion.png",
                         markers={"Golden Cross": bt["results"]["Golden Cross"]["sharpe"],
                                  "Buy & Hold": bt["results"]["Buy & Hold"]["sharpe"],
                                  "Walk-forward": summary.loc["Walk-forward", "sharpe"]})
    return {"wf": wf, "summary": summary, "tests": tests_df, "split": split, "dispersion": disp, "R": R}


# ---------------------------------------------------------------------------
def stage_inference(prices: pd.Series, cfg: Config, asset: AssetConfig, bt: dict,
                    grid: GridResult | None, make_plots: bool = True) -> dict:
    ppy = asset.periods_per_year
    main = bt["results"][MAIN]["returns"]
    rows, family = [], {}
    for b in BENCH:
        rb = bt["results"][b]["returns"]
        lw = sharpe_difference_test(main, rb, ppy)
        bs = bootstrap_sharpe_difference(main, rb, ppy, cfg.bootstrap_reps, cfg.block_mean_length, cfg.bootstrap_seed)
        md = mean_difference_test(main, rb, periods_per_year=ppy)
        al = alpha_test(main, rb, periods_per_year=ppy)
        rows += [{"comparison": f"{MAIN} vs {b}", "test": "Alpha on benchmark (HAC)", "statistic": al["t"],
                  "estimate": al["alpha_ann"], "p_greater": al["p_greater"], "p_two_sided": al["p_two_sided"]},
                 {"comparison": f"{MAIN} vs {b}", "test": "Ledoit-Wolf Sharpe (HAC)", "statistic": lw["t"],
                  "estimate": lw["delta_ann"], "p_greater": lw["p_greater"], "p_two_sided": lw["p_two_sided"]},
                 {"comparison": f"{MAIN} vs {b}", "test": "Stationary bootstrap Sharpe", "statistic": np.nan,
                  "estimate": bs["delta_ann"], "p_greater": bs["p_greater"], "p_two_sided": bs["p_two_sided"]},
                 {"comparison": f"{MAIN} vs {b}", "test": "HAC mean return", "statistic": md["t"],
                  "estimate": md["mean_diff_ann"], "p_greater": md["p_greater"], "p_two_sided": md["p_two_sided"]}]
        family[f"{MAIN} vs {b}"] = lw["p_greater"]
    pairwise = pd.DataFrame(rows)
    holm = holm_bonferroni(family, cfg.alpha)

    ci_rows = []
    for name in (MAIN,) + BENCH:
        for metric in ("sharpe", "max_dd"):
            ci = bootstrap_ci(bt["results"][name]["returns"], metric, ppy, cfg.bootstrap_reps,
                              cfg.block_mean_length, cfg.bootstrap_seed)
            ci_rows.append({"strategy": name, **ci})
    ci_df = pd.DataFrame(ci_rows)

    snoop = {}
    if grid is not None:
        R = net_return_matrix(prices, grid.positions, cfg.transaction_cost)
        for b in BENCH:
            rb = bt["results"][b]["returns"]
            for kind in ("return", "utility", "alpha"):
                diff = performance_differentials(R, rb, kind, cfg.spa_gamma, ppy)
                snoop[f"{b} | {kind}"] = reality_check_spa(diff, cfg.bootstrap_reps, cfg.block_mean_length,
                                                           cfg.bootstrap_seed, ppy)

    tables = out(cfg, asset.key, "tables")
    pairwise.to_csv(tables / "inference_pairwise.csv", index=False)
    holm.to_csv(tables / "inference_holm.csv", index=False)
    ci_df.to_csv(tables / "inference_bootstrap_ci.csv", index=False)
    _json(tables / "inference_snooping.json", snoop)
    log.info("\n=== %s full-sample tests ===\n%s", asset.ticker,
             pairwise[["comparison", "test", "estimate", "p_greater"]].round(4).to_string(index=False))
    for b, s in snoop.items():
        log.info("[%s] snooping vs %-28s RC p=%.3f | SPA p (l/c/u) = %.3f / %.3f / %.3f | "
                 "best %s naive p=%.4f | %d/%d configs positive", asset.ticker, b, s["p_rc"],
                 s["p_spa_lower"], s["p_spa_consistent"], s["p_spa_upper"], s["best_config"],
                 s["best_naive_p"], s["n_configs_positive"], s["k"])
    if make_plots:
        figs = out(cfg, asset.key, "figures")
        for metric in ("sharpe", "max_dd"):
            plots.bootstrap_ci(ci_df, metric, figs / f"fig_ci_{metric}.png")
    return {"pairwise": pairwise, "holm": holm, "ci": ci_df, "snooping": snoop}


# ---------------------------------------------------------------------------
def stage_indicator(prices: pd.Series, cfg: Config, asset: AssetConfig, bt: dict,
                    allow_download: bool = False) -> dict:
    """Predictive content of S(t) for forward risk, beyond volatility and drawdown controls."""
    from .indicator import indicator_analysis
    vix = load_vix(cfg, asset, allow_download)
    extra = pd.DataFrame({"log_vix": np.log(vix)}) if vix is not None else None
    res = indicator_analysis(prices, bt["scored"]["stress"], asset.periods_per_year,
                             cfg.ind_horizons, extra, cfg.ind_burn_in, cfg.ind_crash_quantile)
    tables = out(cfg, asset.key, "tables")
    res["regressions"].to_csv(tables / "indicator_regressions.csv", index=False)
    res["oos"].to_csv(tables / "indicator_oos.csv", index=False)
    res["auc"].to_csv(tables / "indicator_auc.csv", index=False)
    log.info("\n=== %s indicator regressions (controls%s) ===\n%s\n%s\n%s", asset.ticker,
             " incl. VIX" if vix is not None else "",
             res["regressions"].round(4).to_string(index=False),
             res["oos"].round(4).to_string(index=False), res["auc"].round(4).to_string(index=False))
    return res


# ---------------------------------------------------------------------------
def stage_robustness(prices: pd.Series, cfg: Config, asset: AssetConfig, bt: dict,
                     n_jobs: int = -1) -> dict:
    res = robustness.run_all(prices, cfg, asset, bt["components"],
                             cache_dir=out(cfg, asset.key, "cache"), n_jobs=n_jobs)
    tables = out(cfg, asset.key, "tables")
    for name in ("reference_window", "current_window", "weights", "thresholds"):
        res[name].to_csv(tables / f"robustness_{name}.csv", index=False)
    _json(tables / "robustness_summary.json", res["summary"])
    log.info("[%s] robustness:\n%s", asset.ticker, json.dumps(res["summary"], indent=2))
    return res


def stage_ml(prices, cfg, asset, bt) -> pd.DataFrame:
    from .ml import run_experiment
    df = run_experiment(prices, bt["scored"], periods_per_year=asset.periods_per_year)
    df.to_csv(out(cfg, asset.key, "tables") / "ml_experiment.csv", index=False)
    log.info("[%s] ML AUC:\n%s", asset.ticker,
             df.pivot_table(index="model", columns="group", values="auc").round(3).to_string())
    return df


def stage_report(cfg: Config, asset: AssetConfig) -> list[Path]:
    written = report.write_tables(cfg.results_dir, asset.key, asset.name)
    log.info("[%s] wrote %d LaTeX tables", asset.ticker, len(written))
    return written


# ---------------------------------------------------------------------------
def run_smoke(n_jobs: int = 2, keep: bool = False) -> int:
    """End-to-end on synthetic prices with tiny parameters."""
    import shutil
    cfg, asset = smoke_config()
    prices = synthetic_price_series(900, seed=7, name="SYNTH")
    ok = True
    try:
        bt = stage_backtest(prices, cfg, asset, n_jobs=n_jobs, make_plots=True)
        assert bt["scored"]["stress"].between(0, 1).all()
        assert bt["positions"]["position"].between(0, 1).all()
        grid = stage_grid(prices, cfg, asset, n_jobs=n_jobs)
        assert grid.metrics["sharpe"].notna().all()
        wf = stage_walkforward(prices, cfg, asset, grid, bt)
        assert wf["wf"]["n_refits"] >= 1
        inf = stage_inference(prices, cfg, asset, bt, grid)
        assert len(inf["snooping"]) == 3 * len(BENCH)
        rob = stage_robustness(prices, cfg, asset, bt, n_jobs=n_jobs)
        assert len(rob["weights"]) == 27
        ind = stage_indicator(prices, cfg, asset, bt)
        assert not ind["regressions"].empty
        stage_report(cfg, asset)
        log.info("SMOKE: PASS")
    except Exception as exc:                              # pragma: no cover
        ok = False
        log.exception("SMOKE: FAIL (%s)", exc)
    finally:
        if not keep:
            shutil.rmtree(cfg.results_dir, ignore_errors=True)
    return 0 if ok else 1
