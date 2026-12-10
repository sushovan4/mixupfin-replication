import numpy as np
import pandas as pd

from mixupfin.benchmarks import (drawdown_managed_golden_cross, golden_cross, run_all,
                                 vol_managed_golden_cross)


def _px(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    r = 0.0003 + 0.01 * rng.standard_normal(n)
    r[800:900] *= 4                                      # a volatile stretch
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2010-01-01", periods=n))


def test_managed_rules_are_bounded_by_golden_cross_state():
    px = _px()
    gc = golden_cross(px)
    for fn in (vol_managed_golden_cross, drawdown_managed_golden_cross):
        pos = fn(px)
        assert pos.between(0, 1).all()
        assert (pos <= gc + 1e-12).all()
    vm = vol_managed_golden_cross(px)
    calm, stormy = vm.iloc[700:780], vm.iloc[820:900]
    assert (stormy[gc.iloc[820:900] == 1] < 1).any()       # de-risks in the volatile stretch


def test_run_all_includes_new_benchmarks_and_ppy_passthrough():
    out = run_all(_px(), 50, 200, periods_per_year=365)
    assert {"Vol-managed GC", "DD-managed GC", "Golden Cross", "Buy & Hold"} <= set(out)
