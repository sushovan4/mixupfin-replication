"""Command-line entry point: `mixupfin <stage> --asset spy,btc`."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import pipeline
from .config import Config
from .data import fetch_assets, load_asset

STAGES = ("fetch", "backtest", "grid", "walkforward", "inference", "indicator", "robustness", "ml",
          "report", "all", "smoke", "summary")


def _assets(cfg: Config, spec: str) -> list[str]:
    if spec == "paper":
        return list(cfg.paper_assets)
    if spec == "all":
        return list(cfg.assets)
    keys = [k.strip() for k in spec.split(",") if k.strip()]
    unknown = [k for k in keys if k not in cfg.assets]
    if unknown:
        raise SystemExit(f"unknown asset(s) {unknown}; known: {list(cfg.assets)}")
    return keys


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="mixupfin", description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--asset", default="paper", help="comma-separated keys, 'paper' or 'all'")
    p.add_argument("--config", help="JSON config to load (defaults are the paper's)")
    p.add_argument("--data-dir"); p.add_argument("--out-dir")
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--rule", choices=["event", "state"], help="override entry rule")
    p.add_argument("--cost", type=float, help="override one-way transaction cost (decimal)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--force", action="store_true", help="fetch: re-download cached data")
    p.add_argument("--allow-download", action="store_true", help="let analysis stages fetch missing data")
    p.add_argument("--keep", action="store_true", help="smoke: keep results_smoke/")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("mixupfin")
    if args.stage == "summary":
        from .summary import write_summary
        out = write_summary(args.out_dir or "results")
        log.info("cross-asset summary written to %s", out)
        return 0
    if args.stage == "smoke":
        return pipeline.run_smoke(n_jobs=max(1, min(4, args.jobs if args.jobs > 0 else 4)), keep=args.keep)

    cfg = Config.load(args.config) if args.config else Config()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.out_dir:
        cfg.results_dir = args.out_dir
    if args.rule:
        cfg.entry_rule = args.rule
    if args.cost is not None:
        cfg.transaction_cost = args.cost
    cfg.n_jobs = args.jobs
    keys = _assets(cfg, args.asset)

    if args.stage == "fetch":
        df = fetch_assets(cfg, keys, force=args.force)
        log.info("\n%s", df.to_string(index=False))
        return 0

    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    cfg.save(Path(cfg.results_dir) / "config_used.json")
    stages = ["backtest", "grid", "walkforward", "inference", "indicator", "robustness", "report"] \
        if args.stage == "all" else [args.stage]
    plots = not args.no_plots

    for key in keys:
        asset = cfg.assets[key]
        log.info("=" * 72 + "\n %s (%s) w=%d d=%d tau=%d rule=%s\n" + "=" * 72, asset.name,
                 asset.ticker, asset.window, asset.dimension, asset.delay, cfg.entry_rule)
        try:
            prices = load_asset(cfg, asset, offline=not args.allow_download)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            return 2
        log.info("%d observations %s -> %s", len(prices), prices.index[0].date(), prices.index[-1].date())

        if args.stage == "report":
            pipeline.stage_report(cfg, asset)
            continue
        bt = pipeline.stage_backtest(prices, cfg, asset, n_jobs=cfg.n_jobs, make_plots=plots)
        grid = None
        if "grid" in stages:
            grid = pipeline.stage_grid(prices, cfg, asset, n_jobs=cfg.n_jobs, make_plots=plots)
        if "walkforward" in stages or "inference" in stages:
            grid = grid or pipeline.grid_or_load(prices, cfg, asset, n_jobs=cfg.n_jobs)
        if "walkforward" in stages:
            pipeline.stage_walkforward(prices, cfg, asset, grid, bt, make_plots=plots)
        if "inference" in stages:
            pipeline.stage_inference(prices, cfg, asset, bt, grid, make_plots=plots)
        if "indicator" in stages:
            pipeline.stage_indicator(prices, cfg, asset, bt, allow_download=args.allow_download)
        if "robustness" in stages:
            pipeline.stage_robustness(prices, cfg, asset, bt, n_jobs=cfg.n_jobs)
        if "ml" in stages:
            pipeline.stage_ml(prices, cfg, asset, bt)
        if "report" in stages:
            pipeline.stage_report(cfg, asset)
    log.info("outputs under %s", Path(cfg.results_dir).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
