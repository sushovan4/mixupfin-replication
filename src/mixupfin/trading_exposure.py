"""Exploratory (DEVIATIONS.md D8): drawdown of the stress-score rule against an exposure-matched
volatility-managed Golden Cross.

The rule's shallower drawdowns could come only from holding less of the asset. Scaling the
benchmark's position by k = (mean position of the rule) / (mean position of the benchmark) over the
evaluation window equalises average exposure (the remainder in cash at zero return). k uses the
full evaluation window, so this is a diagnostic, not a tradable rule. ``--matched`` adds a
volatility match (full sample) and a tradable rolling exposure match, with a date-block bootstrap.

    python -m mixupfin.trading_exposure --set set_a [--matched]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import campaign as C
from .backtest import max_drawdown, portfolio_returns, sharpe_ratio
from .benchmarks import vol_managed_golden_cross
from .strategy import positions as stress_positions


def _paths(which: str) -> dict:
    """Net daily returns of the rule and of the benchmark under four scalings, per series:
    vm (unscaled), exp (full-sample exposure match), vol (full-sample volatility match) and
    roll (trailing 252-day exposure match, lagged one day, capped at 1: tradable)."""
    out = {}
    for s in C.series_list(which):
        ohlc = C.load_ohlc(s, which)
        raw = C.signals_for(s, which, ohlc, 1)
        S = C.transformed_signals(raw)["S"].reindex(ohlc.index)
        close = ohlc["Close"]
        start = S.first_valid_index()
        if which == "set_b":
            start = max(start, C.SET_B_START)
        ppy = 365 if s["crypto"] else 252
        p_rule = stress_positions(close, S.dropna(), C.CFG.ma_fast, C.CFG.ma_slow, C.CFG.s_low, C.CFG.s_high,
                                  rule="event")["position"].reindex(close.index).fillna(0.0)
        p_vm = vol_managed_golden_cross(close, periods_per_year=ppy).reindex(close.index).fillna(0.0)
        w = close.index >= start
        cost = C.CFG.transaction_cost
        r_rule = portfolio_returns(close, p_rule, cost)
        r_vm = portfolio_returns(close, p_vm, cost)
        k_exp = p_rule[w].mean() / p_vm[w].mean() if p_vm[w].mean() > 0 else np.nan
        k_vol = r_rule[r_rule.index >= start].std() / r_vm[r_vm.index >= start].std()
        k_roll = (p_rule.rolling(252, min_periods=63).mean() / p_vm.rolling(252, min_periods=63).mean()
                  ).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).shift(1).fillna(0.0)
        paths = {"rule": r_rule, "vm": r_vm, "exp": portfolio_returns(close, p_vm * k_exp, cost),
                 "vol": portfolio_returns(close, p_vm * k_vol, cost),
                 "roll": portfolio_returns(close, p_vm * k_roll, cost)}
        out[s["key"]] = {"crypto": s["crypto"], "k_exp": k_exp, "k_vol": k_vol,
                         "df": pd.DataFrame({n: x[x.index >= start] for n, x in paths.items()})}
    return out


def matched(which: str, reps: int = 1000, block: int = 63, seed: int = 0) -> None:
    """Drawdown of the rule against the benchmark under each matching, with a stationary
    bootstrap over dates that resamples all series of a group on the same dates, so that
    drawdowns clustered in common sell-offs stay together (DEVIATIONS.md D8)."""
    P = _paths(which)
    rows = []
    for key, d in P.items():
        r = {"series": key, "crypto": d["crypto"], "k_exp": d["k_exp"], "k_vol": d["k_vol"]}
        for n in ("rule", "vm", "exp", "vol", "roll"):
            r[f"dd_{n}"] = max_drawdown(d["df"][n].to_numpy())
        rows.append(r)
    per = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    summ = []
    for grp, gname in ((True, "crypto"), (False, "non-crypto")):
        keys = [k for k in P if P[k]["crypto"] == grp]
        dates = sorted(set().union(*[P[k]["df"].index for k in keys]))
        panel = {n: pd.DataFrame({k: P[k]["df"][n] for k in keys}).reindex(dates).to_numpy()
                 for n in ("rule", "vm", "exp", "vol", "roll")}
        T = len(dates)

        def wins(idx, bench):
            out = []
            for j in range(len(keys)):
                a, b = panel["rule"][idx, j], panel[bench][idx, j]
                ok = ~np.isnan(a) & ~np.isnan(b)
                out.append(max_drawdown(a[ok]) > max_drawdown(b[ok]))
            return np.mean(out)

        for bench in ("vm", "exp", "vol", "roll"):
            g = per[per.crypto == grp]
            obs = float((g.dd_rule > g[f"dd_{bench}"]).mean())
            draws = []
            for _ in range(reps):
                idx, i = [], int(rng.integers(T))
                while len(idx) < T:
                    idx.append(i)
                    i = int(rng.integers(T)) if rng.random() < 1.0 / block else (i + 1) % T
                draws.append(wins(np.asarray(idx), bench))
            draws = np.asarray(draws)
            summ.append({"group": gname, "benchmark": bench, "n": len(keys),
                         "rule_shallower": int(round(obs * len(keys))), "share": obs,
                         "share_lo95": float(np.quantile(draws, 0.025)),
                         "share_hi95": float(np.quantile(draws, 0.975)),
                         "p_share_le_half": float((1 + (draws <= 0.5).sum()) / (1 + reps)),
                         "median_dd_rule": float(g.dd_rule.median()),
                         "median_dd_bench": float(g[f"dd_{bench}"].median())})
    out = C.OUT / "robust" / which
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "trading_matched_per_series.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "trading_matched_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))


def run(which: str) -> None:
    rows = []
    for s in C.series_list(which):
        ohlc = C.load_ohlc(s, which)
        raw = C.signals_for(s, which, ohlc, 1)
        S = C.transformed_signals(raw)["S"].reindex(ohlc.index)
        close = ohlc["Close"]
        ppy = 365 if s["crypto"] else 252
        start = S.first_valid_index()
        if which == "set_b":
            start = max(start, C.SET_B_START)
        p_rule = stress_positions(close, S.dropna(), C.CFG.ma_fast, C.CFG.ma_slow, C.CFG.s_low, C.CFG.s_high,
                                  rule="event")["position"].reindex(close.index).fillna(0.0)
        p_vm = vol_managed_golden_cross(close, periods_per_year=ppy).reindex(close.index).fillna(0.0)
        w = close.index >= start
        k = p_rule[w].mean() / p_vm[w].mean() if p_vm[w].mean() > 0 else np.nan
        r_rule = portfolio_returns(close, p_rule, C.CFG.transaction_cost)
        r_vm = portfolio_returns(close, p_vm, C.CFG.transaction_cost)
        r_vmk = portfolio_returns(close, p_vm * k, C.CFG.transaction_cost)
        r_rule, r_vm, r_vmk = (x[x.index >= start] for x in (r_rule, r_vm, r_vmk))
        rows.append({"series": s["key"], "crypto": s["crypto"], "exposure_rule": p_rule[w].mean(),
                     "exposure_vm": p_vm[w].mean(), "k": k,
                     "dd_rule": max_drawdown(r_rule.to_numpy()), "dd_vm": max_drawdown(r_vm.to_numpy()),
                     "dd_vm_matched": max_drawdown(r_vmk.to_numpy()),
                     "sharpe_rule": sharpe_ratio(r_rule.to_numpy(), ppy), "sharpe_vm": sharpe_ratio(r_vm.to_numpy(), ppy)})
    d = pd.DataFrame(rows)
    out = C.OUT / "robust" / which
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "trading_exposure_matched.csv", index=False)
    for grp, name in ((True, "crypto"), (False, "non-crypto")):
        g = d[d.crypto == grp]
        n = len(g)
        k_raw = int((g.dd_rule > g.dd_vm).sum())
        k_m = int((g.dd_rule > g.dd_vm_matched).sum())
        print(f"{name}: n={n}, mean exposure rule {g.exposure_rule.mean():.2f} vs VM {g.exposure_vm.mean():.2f}; "
              f"shallower DD than VM {k_raw}/{n} (sign p {sps.binom.sf(k_raw - 1, n, 0.5):.3f}); "
              f"than exposure-matched VM {k_m}/{n} (sign p {sps.binom.sf(k_m - 1, n, 0.5):.3f})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["set_a", "set_b"], required=True)
    ap.add_argument("--matched", action="store_true",
                    help="volatility- and rolling-matched comparisons with a date-block bootstrap")
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.matched:
        matched(a.which, a.reps)
    else:
        run(a.which)


if __name__ == "__main__":
    main()
