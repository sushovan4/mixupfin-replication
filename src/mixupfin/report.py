"""LaTeX table fragments (booktabs) built from the result files on disk."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _fmt(v, nd=3, pct=False):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "--"
    if pct:
        return f"{100 * v:.1f}\\%"
    return f"{v:.{nd}f}"


def strategy_table(df: pd.DataFrame, caption: str, label: str,
                   rows=("TDA Stress GC", "Golden Cross", "Vol-managed GC", "DD-managed GC", "Buy & Hold")) -> str:
    cols = [("ann_return", "Ann.\\ return", True), ("sharpe", "Sharpe", False),
            ("sortino", "Sortino", False), ("max_dd", "Max DD", True),
            ("calmar", "Calmar", False), ("n_round_trips", "Entries", None)]
    lines = ["\\begin{table}[t]\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
             "Strategy & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for r in rows:
        if r not in df.index:
            continue
        cells = []
        for key, _, pct in cols:
            v = df.loc[r, key]
            if pct is None:
                cells.append("--" if pd.isna(v) else str(int(v)))
            else:
                cells.append(_fmt(float(v), 3, pct))
        lines.append(f"{r} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def cost_table(df: pd.DataFrame, caption: str, label: str) -> str:
    piv = df.pivot(index="cost_bps", columns="strategy", values="sharpe")
    lines = ["\\begin{table}[t]\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{r" + "r" * len(piv.columns) + "}", "\\toprule",
             "Cost (bps) & " + " & ".join(piv.columns) + " \\\\", "\\midrule"]
    for c, row in piv.iterrows():
        lines.append(f"{c:g} & " + " & ".join(_fmt(v) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def tests_table(df: pd.DataFrame, caption: str, label: str) -> str:
    lines = ["\\begin{table}[t]\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{llrrr}", "\\toprule",
             "Comparison & Test & Statistic & $p$ (one-sided) & $p$ (two-sided) \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['comparison']} & {r['test']} & {_fmt(r.get('statistic'))} & "
                     f"{_fmt(r.get('p_greater'))} & {_fmt(r.get('p_two_sided'))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def write_tables(results_dir: Path, asset_key: str, asset_name: str) -> list[Path]:
    base = Path(results_dir) / asset_key
    tables, out = base / "tables", base / "latex"
    out.mkdir(parents=True, exist_ok=True)
    written = []

    f = tables / "strategy_comparison.csv"
    if f.exists():
        df = pd.read_csv(f, index_col=0)
        p = out / "tab_strategy_comparison.tex"
        p.write_text(strategy_table(df, f"{asset_name}: full-sample performance, net of costs.",
                                    f"tab:{asset_key}-full"))
        written.append(p)

    f = tables / "cost_sensitivity.csv"
    if f.exists():
        p = out / "tab_cost_sensitivity.tex"
        p.write_text(cost_table(pd.read_csv(f), f"{asset_name}: Sharpe ratio by one-way cost.",
                                f"tab:{asset_key}-cost"))
        written.append(p)

    f = tables / "walkforward_summary.csv"
    if f.exists():
        df = pd.read_csv(f, index_col=0)
        p = out / "tab_walkforward.tex"
        p.write_text(strategy_table(df, f"{asset_name}: out-of-sample performance of the "
                                    "walk-forward selection against benchmarks over the same period.",
                                    f"tab:{asset_key}-wf", rows=tuple(df.index)))
        written.append(p)

    f = tables / "inference_pairwise.csv"
    if f.exists():
        p = out / "tab_inference.tex"
        p.write_text(tests_table(pd.read_csv(f), f"{asset_name}: pairwise tests, full sample.",
                                 f"tab:{asset_key}-tests"))
        written.append(p)
    return written
