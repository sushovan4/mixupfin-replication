import numpy as np
import pandas as pd

from mixupfin.indicator import auc, clark_west, indicator_analysis, ols_hac, oos_r2_nested


def test_ols_hac_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 2))
    y = 1.0 + 2.0 * X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.standard_normal(2000)
    res = ols_hac(y, X, 5)
    assert np.allclose(res["beta"], [1.0, 2.0, -0.5], atol=0.02) and res["r2"] > 0.99
    assert abs(res["t"][1]) > 50


def test_auc_perfect_and_random():
    e = np.array([0, 0, 0, 1, 1], bool)
    assert auc(np.array([1, 2, 3, 4, 5]), e) == 1.0
    assert auc(np.array([5, 4, 3, 2, 1]), e) == 0.0


def test_oos_r2_positive_when_predictor_matters():
    rng = np.random.default_rng(1)
    n = 1500
    s = rng.standard_normal(n)
    c = rng.standard_normal(n)
    y = 0.8 * s + 0.3 * c + rng.standard_normal(n)
    out = oos_r2_nested(y, c[:, None], np.column_stack([s, c]), horizon=5, burn_in=300, lags=5)
    assert out["r2_oos"] > 0.2 and out["cw_p"] < 0.01


def test_indicator_analysis_runs_and_flags_informative_stress():
    rng = np.random.default_rng(2)
    n = 2500
    idx = pd.bdate_range("2010-01-01", periods=n)
    # volatility regime that the "stress" series anticipates
    vol = np.where(np.sin(np.arange(n) / 120) > 0.3, 0.025, 0.008)
    r = 0.0003 + vol * rng.standard_normal(n)
    px = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    stress = pd.Series(np.clip(np.roll(vol, -15) / 0.025 + 0.05 * rng.standard_normal(n), 0, 1), index=idx)
    res = indicator_analysis(px, stress, 252, horizons=(21,), burn_in=500)
    reg = res["regressions"]
    full = reg[(reg["spec"] == "stress + controls") & (reg["target"] == "fwd_log_rv")].iloc[0]
    assert full["coef_stress"] > 0 and full["p_stress"] < 0.05
    assert set(res["oos"].columns) >= {"r2_oos", "cw_t", "cw_p"}
    assert res["auc"]["auc"].between(0, 1).all()
