"""Exploratory (DEVIATIONS.md D8): drawdown of the stress-score rule against an exposure-matched
volatility-managed Golden Cross.

The rule's shallower drawdowns could come only from holding less of the asset. Scaling the
benchmark's position by k = (mean position of the rule) / (mean position of the benchmark) over the
evaluation window equalises average exposure (the remainder in cash at zero return). k uses the
full evaluation window, so this is a diagnostic, not a tradable rule.

    python -m mixupfin.trading_exposure --set set_a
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
    run(ap.parse_args(argv).which)


if __name__ == "__main__":
    main()
