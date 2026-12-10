"""Placebo tests: is it the topology, or the stop-out rule?

The TDA Stress GC combines S(t) with an event-driven rule (enter only on a
Golden Cross, stay flat after a stress-driven exit until the next cross).  The
rule could deliver the gains with any stress-like input.  Three placebos keep
the rule, the thresholds, the costs and the walk-forward protocol fixed and
change only the input score:

* ``vol``   -- trailing realised volatility of log returns over the same window
               w, passed through the same transform as S(t): causal expanding
               min-max, 30-day trailing mean, clip to [0, 1].  Four lookbacks
               (one per grid window) play the role of the 72 configurations.
* ``rank``  -- the same volatility, mapped through the full-sample quantile
               function of the matching S(t) series, so the placebo has exactly
               the distribution of S(t) (same exposure levels) and differs only
               in *timing*.  Uses full-sample distributions: a diagnostic, not a
               tradable rule.
* ``shift`` -- every S(t) series of the grid is rotated circularly by the same
               random offset (at least one year), which keeps each series'
               distribution and autocorrelation but breaks its alignment with
               prices.  Repeating this gives a null distribution for the grid
               summaries and for the walk-forward strategy.

Inputs are the cached grid stress series (results/<asset>/grid/grid_stress.csv)
and cached prices; no topology is recomputed.

    python -m mixupfin.placebo --asset all --results results_pegasus/results --shifts 200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import sharpe_ratio
from .config import Config
from .data import load_price_series
from .stats import sharpe_difference_test
from .strategy import golden_cross_signal
from .walkforward import expanding_selection

ALL = ["spy", "spy_long", "qqq", "iwm", "efa", "eem", "tlt", "gld", "btc", "eth"]


# ---------------------------------------------------------------------------
# fast numpy versions of strategy.positions(rule="event") and portfolio_returns
def event_positions(gc: np.ndarray, dc: np.ndarray, s: np.ndarray,
                    s_low: float, s_high: float) -> np.ndarray:
    size = np.clip((s_high - s) / (s_high - s_low), 0.0, 1.0)
    pos = np.zeros(len(s))
    cur = 0.0
    for i in range(len(s)):
        if gc[i] == 1 and s[i] < s_high:
            cur = size[i]
        elif dc[i] == 1:
            cur = 0.0
        elif gc[i] != 1 and cur > 0:
            cur = size[i]
        pos[i] = cur
    return pos


def net_returns(ret: np.ndarray, pos: np.ndarray, tc: float) -> np.ndarray:
    """net[t] = pos[t-1] ret[t] - tc |pos[t-1] - pos[t-2]|, t >= 1 (as backtest.portfolio_returns)."""
    prev = np.concatenate([[0.0], pos[:-1]])
    delta = np.abs(pos - prev)
    return pos[:-1] * ret[1:] - tc * delta[:-1]


def max_drawdown(r: np.ndarray) -> float:
    w = np.cumprod(1.0 + r)
    return float((w / np.maximum.accumulate(w) - 1.0).min())


def ann_return(r: np.ndarray, ppy: int) -> float:
    return float(np.prod(1.0 + r) ** (ppy / len(r)) - 1.0)


def metrics(r: np.ndarray, pos: np.ndarray | None, ppy: int) -> dict:
    out = {"sharpe": sharpe_ratio(r, ppy), "max_dd": max_drawdown(r), "ann_return": ann_return(r, ppy)}
    if pos is not None:
        out["time_invested"] = float((pos > 0).mean())
    return out


# ---------------------------------------------------------------------------
# placebo scores
def transform_like_stress(x: pd.Series, smooth: int) -> pd.Series:
    lo = x.expanding().min()
    rng = (x.expanding().max() - lo).replace(0, 1.0)
    z = ((x - lo) / rng).clip(0, 1)
    return z.rolling(smooth, min_periods=1).mean().clip(0, 1)


def vol_score(prices: pd.Series, window: int, valid_from, smooth: int) -> pd.Series:
    lr = np.log(prices).diff()
    rv = lr.rolling(window).std()
    rv = rv[rv.index >= valid_from]
    return transform_like_stress(rv, smooth).reindex(prices.index)


def rank_matched(vol_raw: pd.Series, stress: pd.Series) -> pd.Series:
    """Map vol through its full-sample CDF and the full-sample quantile function of stress."""
    v = vol_raw.dropna()
    s = np.sort(stress.dropna().to_numpy())
    u = v.rank(pct=True, method="average").to_numpy()
    q = np.quantile(s, np.clip(u, 0, 1))
    return pd.Series(q, index=v.index).reindex(stress.index)


def rotate(s: pd.Series, k: int) -> pd.Series:
    """Circularly rotate the valid part of s by k observations."""
    valid = s.notna().to_numpy()
    out = s.copy()
    vals = s.to_numpy()[valid]
    out.iloc[np.flatnonzero(valid)] = np.roll(vals, k)
    return out


# ---------------------------------------------------------------------------
class Asset:
    def __init__(self, key: str, results: Path, cfg: Config):
        a = cfg.assets[key]
        self.key, self.ppy, self.cfg = key, a.periods_per_year, cfg
        self.prices = load_price_series(a.ticker, a.start, a.end, cfg.price_col, cfg.data_dir)
        g = results / key / "grid"
        self.stress = pd.read_csv(g / "grid_stress.csv", index_col=0, parse_dates=True)
        self.stress = self.stress.reindex(self.prices.index)
        self.grid_pos = pd.read_csv(g / "grid_positions.csv", index_col=0, parse_dates=True)
        self.argmax = json.loads((g / "grid_argmax.json").read_text())["argmax"]
        ma = golden_cross_signal(self.prices, cfg.ma_fast, cfg.ma_slow)
        self.gc, self.dc = ma["gc"].to_numpy(), ma["dc"].to_numpy()
        self.ret = self.prices.pct_change().to_numpy()
        self.dates = self.prices.index[1:]
        self.labels = list(self.stress.columns)

    def run(self, score: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        s = score.ffill().fillna(0.0).to_numpy()
        pos = event_positions(self.gc, self.dc, s, self.cfg.s_low, self.cfg.s_high)
        return net_returns(self.ret, pos, self.cfg.transaction_cost), pos

    def matrix(self, scores: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
        R, P = {}, {}
        for k, sc in scores.items():
            R[k], P[k] = self.run(sc)
        return (pd.DataFrame(R, index=self.dates),
                pd.DataFrame(P, index=self.prices.index))

    def walkforward(self, R: pd.DataFrame) -> pd.Series:
        return expanding_selection(R, self.ppy, self.cfg.wf_burn_in_years,
                                   self.cfg.wf_refit, self.cfg.wf_selection_metric)["oos_returns"]

    def grid_summary(self, R: pd.DataFrame) -> dict:
        sh = R.apply(lambda c: sharpe_ratio(c.to_numpy(), self.ppy))
        dd = R.apply(lambda c: max_drawdown(c.to_numpy()))
        return {"grid_max_sharpe": float(sh.max()), "grid_median_sharpe": float(sh.median()),
                "grid_median_max_dd": float(dd.median())}


def _window_of(label: str) -> int:
    return int(label.split("_")[0][1:])


def _shift_draw(A: Asset, k: int) -> dict:
    scores = {c: rotate(A.stress[c], k) for c in A.labels}
    R, _ = A.matrix(scores)
    wf = A.walkforward(R).to_numpy()
    return {"k": k, **A.grid_summary(R), "wf_sharpe": sharpe_ratio(wf, A.ppy),
            "wf_max_dd": max_drawdown(wf)}


def run_asset(key: str, results: Path, cfg: Config, n_shifts: int, seed: int, n_jobs: int) -> dict:
    A = Asset(key, results, cfg)
    out_dir = results / key / "tables"

    # --- actual TDA scores (sanity check against the cached grid positions)
    R_tda, P_tda = A.matrix({c: A.stress[c] for c in A.labels})
    gp = A.grid_pos.reindex(P_tda.index)[A.argmax].fillna(0.0).to_numpy()
    mismatch = float(np.nanmax(np.abs(gp - P_tda[A.argmax].to_numpy())))
    if mismatch > 1e-9:
        raise RuntimeError(f"{key}: event_positions does not reproduce grid positions ({mismatch:.2e})")

    # --- placebo scores
    windows = sorted({_window_of(c) for c in A.labels})
    first_valid = {c: A.stress[c].first_valid_index() for c in A.labels}
    lr = np.log(A.prices).diff()
    vol_scores, rank_scores = {}, {}
    for w in windows:
        # the same warm-up as the TDA configurations with this window
        start = min(first_valid[c] for c in A.labels if _window_of(c) == w)
        vol_scores[f"vol_w{w}"] = vol_score(A.prices, w, start, cfg.smooth_window)
    for c in A.labels:
        w = _window_of(c)
        raw = lr.rolling(w).std()
        raw = raw[raw.index >= first_valid[c]]
        rank_scores[c] = rank_matched(raw, A.stress[c])
    R_vol, P_vol = A.matrix(vol_scores)
    R_rank, P_rank = A.matrix(rank_scores)

    wf = {"TDA": A.walkforward(R_tda), "Vol placebo": A.walkforward(R_vol),
          "Rank-matched placebo": A.walkforward(R_rank)}
    oos_idx = wf["TDA"].index
    wf = {k: v.reindex(oos_idx) for k, v in wf.items()}

    best_w = _window_of(A.argmax)
    rows = []
    for name, R, P, col in (("TDA", R_tda, P_tda, A.argmax),
                            ("Vol placebo", R_vol, P_vol, f"vol_w{best_w}"),
                            ("Rank-matched placebo", R_rank, P_rank, A.argmax)):
        rows.append({"asset": key, "strategy": name, "scope": "full sample, TDA argmax config",
                     "config": col, **metrics(R[col].to_numpy(), P[col].to_numpy(), A.ppy)})
        rows.append({"asset": key, "strategy": name, "scope": "full sample, grid summary",
                     "config": f"{R.shape[1]} configs", **A.grid_summary(R)})
        r = wf[name].to_numpy()
        rows.append({"asset": key, "strategy": name, "scope": "walk-forward OOS",
                     "config": "expanding re-selection", **metrics(r, None, A.ppy)})
    summary = pd.DataFrame(rows)

    tests = []
    for scope, a, bmap in (
        ("full sample, TDA argmax config", pd.Series(R_tda[A.argmax]),
         {"Vol placebo": R_vol[f"vol_w{best_w}"], "Rank-matched placebo": R_rank[A.argmax]}),
        ("walk-forward OOS", wf["TDA"],
         {"Vol placebo": wf["Vol placebo"], "Rank-matched placebo": wf["Rank-matched placebo"]}),
    ):
        for b_name, b in bmap.items():
            t = sharpe_difference_test(a, b, A.ppy)
            tests.append({"asset": key, "scope": scope, "comparison": f"TDA vs {b_name}",
                          "sharpe_tda": t.get("sharpe_a"), "sharpe_placebo": t.get("sharpe_b"),
                          "delta": t["delta_ann"], "t": t["t"], "p_greater": t["p_greater"],
                          "p_two_sided": t["p_two_sided"]})
    tests = pd.DataFrame(tests)

    # --- circular-shift null
    n_valid = int(A.stress[A.argmax].notna().sum())
    rng = np.random.default_rng(seed)
    lo = A.ppy
    ks = rng.integers(lo, n_valid - lo, size=n_shifts)
    draws = Parallel(n_jobs=n_jobs)(delayed(_shift_draw)(A, int(k)) for k in ks)
    null = pd.DataFrame(draws)
    wf_tda = wf["TDA"].to_numpy()
    actual = {**A.grid_summary(R_tda), "wf_sharpe": sharpe_ratio(wf_tda, A.ppy),
              "wf_max_dd": max_drawdown(wf_tda)}
    shift_rows = []
    for stat, actual_v in actual.items():
        nv = null[stat].to_numpy()
        # higher is better for every statistic (drawdowns are negative numbers)
        p = (1 + np.sum(nv >= actual_v)) / (1 + len(nv))
        shift_rows.append({"asset": key, "statistic": stat, "actual": actual_v,
                           "null_median": float(np.median(nv)), "null_p05": float(np.quantile(nv, 0.05)),
                           "null_p95": float(np.quantile(nv, 0.95)), "p_value": float(p),
                           "n_shifts": len(nv)})
    shift = pd.DataFrame(shift_rows)

    summary.to_csv(out_dir / "placebo_summary.csv", index=False)
    tests.to_csv(out_dir / "placebo_tests.csv", index=False)
    shift.to_csv(out_dir / "placebo_shift_null.csv", index=False)
    null.to_csv(out_dir / "placebo_shift_draws.csv", index=False)
    print(f"[{key}] done: WF Sharpe TDA {actual['wf_sharpe']:.3f}, "
          f"vol {sharpe_ratio(wf['Vol placebo'].to_numpy(), A.ppy):.3f}, "
          f"rank {sharpe_ratio(wf['Rank-matched placebo'].to_numpy(), A.ppy):.3f}", flush=True)
    return {"summary": summary, "tests": tests, "shift": shift}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--asset", default="all")
    p.add_argument("--results", default="results_pegasus/results")
    p.add_argument("--shifts", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args(argv)
    cfg = Config()
    keys = ALL if args.asset == "all" else args.asset.split(",")
    res = Path(args.results)
    outs = [run_asset(k, res, cfg, args.shifts, args.seed, args.jobs) for k in keys]
    if args.asset == "all":
        s = res / "summary"
        pd.concat([o["summary"] for o in outs]).to_csv(s / "cross_asset_placebo.csv", index=False)
        pd.concat([o["tests"] for o in outs]).to_csv(s / "cross_asset_placebo_tests.csv", index=False)
        pd.concat([o["shift"] for o in outs]).to_csv(s / "cross_asset_placebo_shift.csv", index=False)
        print("wrote", s / "cross_asset_placebo*.csv")


if __name__ == "__main__":
    main()
