"""Figures.  All functions save to `path` and return the figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"TDA Stress GC": "#1a6faf", "Buy & Hold": "#7f7f7f", "Golden Cross": "#e07b23",
           "EMA 20/50": "#2ca02c", "MACD + RSI": "#9467bd", "RSI Reversion": "#8c564b",
           "Bollinger Bands": "#e377c2", "MACD+RSI Dual": "#17becf",
           "Walk-forward": "#1a6faf", "Paper config (in-sample)": "#d62728"}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def price_stress(prices, stress, signals, s_low, s_high, title, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(prices.index, prices.to_numpy(), lw=1.0, color="#1f77b4", label=title)
    gc_d = signals.index[signals["gc"] == 1]
    dc_d = signals.index[signals["dc"] == 1]
    ax1.scatter(gc_d, prices.reindex(gc_d), marker="^", color="green", s=55, zorder=5, label="Golden Cross")
    ax1.scatter(dc_d, prices.reindex(dc_d), marker="v", color="red", s=55, zorder=5, label="Death Cross")
    ax1.set_ylabel("Price"); ax1.legend(fontsize=9); ax1.grid(alpha=0.3)
    ax2.plot(stress.index, stress.to_numpy(), color="#c0392b", lw=1.0, label="Stress S(t)")
    ax2.fill_between(stress.index, 0, stress.to_numpy(), color="#c0392b", alpha=0.18)
    ax2.axhline(s_low, ls="--", lw=0.9, color="green", label=f"theta_lo = {s_low}")
    ax2.axhline(s_high, ls="--", lw=0.9, color="grey", label=f"theta_hi = {s_high}")
    ax2.set_ylim(0, 1); ax2.set_ylabel("S(t)"); ax2.set_xlabel("Date")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def cumulative_wealth(returns: dict, path, log_scale=True, title=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, r in returns.items():
        r = r.dropna()
        ax.plot(r.index, (1 + r).cumprod().to_numpy(), lw=1.2, color=COLOURS.get(name), label=name)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylabel("Cumulative wealth"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def drawdown(returns: dict, path, keys=("TDA Stress GC", "Golden Cross", "Buy & Hold")):
    fig, ax = plt.subplots(figsize=(12, 4))
    for name in keys:
        if name not in returns:
            continue
        w = (1 + returns[name].dropna()).cumprod()
        dd = w / w.cummax() - 1
        ax.plot(dd.index, dd.to_numpy(), lw=1.0, color=COLOURS.get(name), label=name)
        ax.fill_between(dd.index, dd.to_numpy(), 0, color=COLOURS.get(name), alpha=0.12)
    ax.set_ylabel("Drawdown"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def grid_heatmaps(grid: pd.DataFrame, metric: str, path, highlight: tuple | None = None):
    """One heatmap per embedding dimension: window x delay."""
    dims = sorted(grid["dimension"].unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(4.2 * len(dims), 3.8), squeeze=False)
    vals = grid[metric].to_numpy(dtype=float)
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    for ax, d in zip(axes[0], dims):
        sub = grid[grid["dimension"] == d].pivot(index="window", columns="delay", values=metric)
        im = ax.imshow(sub.to_numpy(dtype=float), aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(sub.columns))); ax.set_xticklabels(sub.columns)
        ax.set_yticks(range(len(sub.index))); ax.set_yticklabels(sub.index)
        ax.set_xlabel("delay tau"); ax.set_ylabel("window w"); ax.set_title(f"d = {d}")
        for i, w in enumerate(sub.index):
            for j, t in enumerate(sub.columns):
                v = sub.loc[w, t]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v < (vmin + vmax) / 2 else "black")
        if highlight and highlight[1] == d:
            i = list(sub.index).index(highlight[0]); j = list(sub.columns).index(highlight[2])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=2))
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label=metric)
    return _save(fig, path)


def walkforward(oos: dict, path_df: pd.DataFrame, path, title=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, r in oos.items():
        r = r.dropna()
        ax1.plot(r.index, (1 + r).cumprod().to_numpy(), lw=1.2, color=COLOURS.get(name), label=name)
    ax1.set_yscale("log"); ax1.set_ylabel("Cumulative wealth (OOS)"); ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    if title:
        ax1.set_title(title)
    d = pd.to_datetime(path_df["refit_date"])
    ax2.step(d, path_df["train_score"], where="post", color="#555", label="train score of chosen")
    ax2.step(d, path_df["test_sharpe"], where="post", color="#1a6faf", label="realised OOS Sharpe")
    for x, lab in zip(d, path_df["chosen"]):
        ax2.text(x, ax2.get_ylim()[1] if ax2.get_ylim()[1] else 1, lab, rotation=90, fontsize=6, va="top")
    ax2.axhline(0, color="k", lw=0.5); ax2.legend(fontsize=7); ax2.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def dispersion(disp: pd.DataFrame, metric: str, path, markers: dict | None = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(disp[metric].dropna(), bins=20, color="#1a6faf", alpha=0.75)
    for name, v in (markers or {}).items():
        ax.axvline(v, color=COLOURS.get(name, "k"), ls="--", label=f"{name}: {v:.2f}")
    ax.set_xlabel(metric); ax.set_ylabel("configurations"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def bootstrap_ci(ci_df: pd.DataFrame, metric: str, path):
    sub = ci_df[ci_df["metric"] == metric]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    y = np.arange(len(sub))
    ax.errorbar(sub["observed"], y, xerr=[sub["observed"] - sub["ci_lower"],
                                         sub["ci_upper"] - sub["observed"]],
                fmt="o", color="#1a6faf", capsize=4)
    ax.set_yticks(y); ax.set_yticklabels(sub["strategy"]); ax.set_xlabel(metric); ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)
