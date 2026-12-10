"""Cross-asset summary: one table per question, built from results/<asset>/tables."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

MAIN = "TDA Stress GC"


def _read(path: Path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def collect(results_dir: Path) -> dict[str, pd.DataFrame]:
    results_dir = Path(results_dir)
    full, wf, tests, snoop, ind, rob, grid = [], [], [], [], [], [], []
    for adir in sorted(p for p in results_dir.iterdir() if (p / "tables").is_dir()):
        key, t = adir.name, adir / "tables"
        meta = _json(t / "backtest_meta.json") or {}
        df = _read(t / "strategy_comparison.csv", index_col=0)
        if df is not None:
            for strat in (MAIN, "Golden Cross", "Vol-managed GC", "DD-managed GC", "Buy & Hold"):
                if strat in df.index:
                    full.append({"asset": key, "strategy": strat, "sample": "-".join(meta.get("sample", ["", ""]))[:4]
                                 + "/" + "-".join(meta.get("sample", ["", ""]))[11:15],
                                 **df.loc[strat, ["ann_return", "sharpe", "sortino", "max_dd", "calmar",
                                                  "n_round_trips", "time_invested", "turnover"]].to_dict()})
        g = _json(adir / "grid" / "grid_argmax.json")
        if g:
            grid.append({"asset": key, **g})
        df = _read(t / "walkforward_summary.csv", index_col=0)
        wm = _json(t / "walkforward_meta.json") or {}
        if df is not None:
            for strat in df.index:
                wf.append({"asset": key, "strategy": strat, "oos_start": wm.get("oos_period", ["", ""])[0][:4],
                           "oos_end": wm.get("oos_period", ["", ""])[1][:4], "n_refits": wm.get("n_refits"),
                           **df.loc[strat, ["ann_return", "sharpe", "sortino", "max_dd", "calmar"]].to_dict()})
            ss = wm.get("split_sample", {})
            grid[-1:] and grid[-1].update({"split_rank_of_chosen": ss.get("test_rank_of_chosen"),
                                           "split_rank_corr": ss.get("rank_correlation_train_test"),
                                           "frac_configs_sharpe_above_gc": wm.get("grid_frac_sharpe_above_gc")})
        for fname, scope in (("walkforward_tests.csv", "walk-forward OOS"), ("inference_pairwise.csv", "full sample")):
            df = _read(t / fname)
            if df is not None:
                for _, r in df.iterrows():
                    tests.append({"asset": key, "scope": scope, **r.to_dict()})
        sn = _json(t / "inference_snooping.json")
        if sn:
            for fam, s in sn.items():
                bench, _, kind = fam.partition(" | ")
                snoop.append({"asset": key, "benchmark": bench, "differential": kind or "return",
                              "p_rc": s["p_rc"], "p_spa_consistent": s["p_spa_consistent"],
                              "p_spa_lower": s["p_spa_lower"], "best_config": s["best_config"],
                              "best_naive_p": s["best_naive_p"], "n_positive": s["n_configs_positive"], "k": s["k"]})
        df = _read(t / "indicator_regressions.csv")
        if df is not None:
            sub = df[df["spec"] == "stress + controls"]
            oos = _read(t / "indicator_oos.csv")
            for _, r in sub.iterrows():
                o = oos[(oos["horizon"] == r["horizon"]) & (oos["target"] == r["target"])] if oos is not None else None
                ind.append({"asset": key, "horizon": r["horizon"], "target": r["target"],
                            "t_stress": r["t_stress"], "p_stress": r["p_stress"],
                            "delta_adj_r2": r.get("delta_adj_r2_vs_controls"),
                            "r2_oos": float(o["r2_oos"].iloc[0]) if o is not None and len(o) else None,
                            "cw_p": float(o["cw_p"].iloc[0]) if o is not None and len(o) else None})
        rs = _json(t / "robustness_summary.json")
        if rs:
            rob.append({"asset": key, **{k: v for k, v in rs.items() if k != "asset"}})
    return {"full_sample": pd.DataFrame(full), "grid": pd.DataFrame(grid), "walkforward": pd.DataFrame(wf),
            "tests": pd.DataFrame(tests), "snooping": pd.DataFrame(snoop), "indicator": pd.DataFrame(ind),
            "robustness": pd.DataFrame(rob)}


def headline(tables: dict) -> pd.DataFrame:
    """One row per asset: in-sample vs walk-forward vs competitors, with the tests that matter."""
    wf, full, tests, snoop = tables["walkforward"], tables["full_sample"], tables["tests"], tables["snooping"]
    rows = []
    for asset in sorted(set(full["asset"]) if len(full) else []):
        r = {"asset": asset}
        f = full[full["asset"] == asset].set_index("strategy")
        for s, lab in ((MAIN, "is_tda"), ("Golden Cross", "is_gc"), ("Vol-managed GC", "is_volgc"), ("Buy & Hold", "is_bh")):
            if s in f.index:
                r[f"{lab}_sharpe"] = f.loc[s, "sharpe"]; r[f"{lab}_dd"] = f.loc[s, "max_dd"]
        w = wf[wf["asset"] == asset].set_index("strategy") if len(wf) else pd.DataFrame()
        for s, lab in (("Walk-forward", "oos_wf"), ("Golden Cross", "oos_gc"), ("Vol-managed GC", "oos_volgc"), ("Buy & Hold", "oos_bh")):
            if s in w.index:
                r[f"{lab}_sharpe"] = w.loc[s, "sharpe"]; r[f"{lab}_dd"] = w.loc[s, "max_dd"]
        t = tests[(tests["asset"] == asset) & (tests["scope"] == "walk-forward OOS")] if len(tests) else pd.DataFrame()
        for bench, lab in (("Golden Cross", "gc"), ("Vol-managed GC", "volgc"), ("Buy & Hold", "bh")):
            sub = t[(t["comparison"] == f"Walk-forward vs {bench}") & (t["test"] == "Ledoit-Wolf Sharpe (HAC)")]
            if len(sub):
                r[f"p_lw_wf_vs_{lab}"] = float(sub["p_greater"].iloc[0])
            sub = t[(t["comparison"] == f"Walk-forward vs {bench}") & (t["test"] == "Alpha on benchmark (HAC)")]
            if len(sub):
                r[f"p_alpha_wf_vs_{lab}"] = float(sub["p_greater"].iloc[0])
        s = snoop[snoop["asset"] == asset] if len(snoop) else pd.DataFrame()
        for bench, lab in (("Golden Cross", "gc"), ("Vol-managed GC", "volgc")):
            for kind in ("return", "utility", "alpha"):
                sub = s[(s["benchmark"] == bench) & (s["differential"] == kind)]
                if len(sub):
                    r[f"spa_{kind}_vs_{lab}"] = float(sub["p_spa_consistent"].iloc[0])
        rows.append(r)
    return pd.DataFrame(rows)


def write_summary(results_dir: Path, out_dir: Path | None = None) -> Path:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = collect(results_dir)
    for name, df in tables.items():
        df.to_csv(out_dir / f"cross_asset_{name}.csv", index=False)
    hl = headline(tables)
    hl.to_csv(out_dir / "headline.csv", index=False)
    with open(out_dir / "headline.md", "w") as fh:
        fh.write("# Cross-asset headline\n\n")
        if len(hl):
            fh.write(hl.round(3).to_markdown(index=False) + "\n\n")
        for name in ("walkforward", "snooping", "indicator", "grid"):
            df = tables[name]
            if len(df):
                fh.write(f"## {name}\n\n" + df.round(3).to_markdown(index=False) + "\n\n")
    return out_dir
