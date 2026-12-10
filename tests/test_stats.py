import numpy as np
import pandas as pd

from mixupfin.stats import (bootstrap_ci, bootstrap_sharpe_difference, hac_cov, holm_bonferroni,
                            mean_difference_test, reality_check_spa, sharpe_difference_test,
                            stationary_bootstrap_indices)


def _series(n, mu, sd, seed):
    rng = np.random.default_rng(seed)
    return pd.Series(mu + sd * rng.standard_normal(n), index=pd.bdate_range("2000-01-01", periods=n))


def test_hac_zero_lags_is_variance():
    x = np.random.default_rng(0).standard_normal(500)
    assert abs(hac_cov(x, 0)[0, 0] - x.var()) < 1e-12


def test_stationary_bootstrap_indices_valid_and_block_length():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(5000, 20.0, rng)
    assert idx.min() >= 0 and idx.max() < 5000 and len(idx) == 5000
    breaks = np.sum(np.diff(idx) % 5000 != 1)
    assert 150 < breaks < 350          # ~ n / mean_block = 250


def test_sharpe_difference_identical_series_is_zero():
    a = _series(1000, 0.0005, 0.01, 1)
    res = sharpe_difference_test(a, a.copy())
    assert abs(res["delta_ann"]) < 1e-12 and res["p_two_sided"] > 0.99


def test_sharpe_difference_detects_clear_improvement():
    a = _series(2000, 0.002, 0.01, 2)
    b = _series(2000, 0.0, 0.01, 3)
    assert sharpe_difference_test(a, b)["p_greater"] < 0.01
    assert bootstrap_sharpe_difference(a, b, n_reps=300)["p_greater"] < 0.02
    assert mean_difference_test(a, b)["p_greater"] < 0.01


def test_bootstrap_ci_brackets_observed():
    r = _series(800, 0.0005, 0.01, 4)
    ci = bootstrap_ci(r, "sharpe", n_reps=200)
    assert ci["ci_lower"] <= ci["observed"] <= ci["ci_upper"]


def test_reality_check_controls_size_and_has_power():
    rng = np.random.default_rng(5)
    n, k = 1500, 30
    noise = pd.DataFrame(rng.standard_normal((n, k)) * 0.01, columns=[f"c{i}" for i in range(k)])
    null = reality_check_spa(noise, n_reps=300, seed=1)
    assert null["p_rc"] > 0.05 and null["p_spa_consistent"] > 0.05
    strong = noise.copy()
    strong["c3"] += 0.0015
    alt = reality_check_spa(strong, n_reps=300, seed=1)
    assert alt["p_rc"] < 0.05 and alt["p_spa_consistent"] < 0.05 and alt["best_config"] == "c3"
    assert alt["p_spa_lower"] <= alt["p_spa_consistent"] <= alt["p_spa_upper"] + 1e-12


def test_holm_monotone_conservative():
    h = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.2})
    assert h["p_holm"].is_monotonic_increasing and (h["p_holm"] >= h["p_raw"]).all()


def test_performance_differentials_and_alpha():
    from mixupfin.stats import alpha_test, performance_differentials
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2000-01-01", periods=3000)
    b = pd.Series(0.0004 + 0.01 * rng.standard_normal(3000), index=idx)
    R = pd.DataFrame({"half": 0.5 * b + 0.0002,                       # same Sharpe-ish, lower var, +alpha
                      "same": b.copy(),
                      "noisy": b + 0.01 * rng.standard_normal(3000)}, index=idx)
    d_ret = performance_differentials(R, b, "return")
    d_util = performance_differentials(R, b, "utility", gamma=5.0)
    d_alpha = performance_differentials(R, b, "alpha")
    assert abs(d_ret["same"].mean()) < 1e-15 and abs(d_alpha["same"].mean()) < 1e-12
    assert d_util["half"].mean() > d_ret["half"].mean()      # utility rewards the variance cut
    assert abs(d_alpha["half"].mean() - 0.0002) < 1e-12       # beta=0.5 removed, alpha recovered
    a = alpha_test(R["half"], b)
    assert abs(a["beta"] - 0.5) < 1e-9 and a["p_greater"] < 1e-6
