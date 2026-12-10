"""Inference for strategy comparisons under serial dependence and data snooping.

- HAC (Newey-West) tests on mean return differentials.
- Ledoit & Wolf (2008) HAC test for the difference of two Sharpe ratios.
- Politis & Romano stationary bootstrap: confidence intervals and a
  bootstrap Sharpe-difference test.
- White (2000) Reality Check and Hansen (2005) SPA over a family of
  configurations against a benchmark, the standard correction for having
  searched a parameter grid.
- Holm-Bonferroni step-down for a small family of pairwise tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .backtest import max_drawdown, sharpe_ratio


# ---------------------------------------------------------------------------
# HAC
# ---------------------------------------------------------------------------
def newey_west_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def hac_cov(x: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Bartlett-kernel long-run covariance of the rows of x (n x k)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if lags is None:
        lags = newey_west_lags(n)
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    for l in range(1, min(lags, n - 1) + 1):
        g = xc[l:].T @ xc[:-l] / n
        s += (1 - l / (lags + 1)) * (g + g.T)
    return s


def _p_values(t: float) -> dict:
    return {"p_two_sided": float(2 * sps.norm.sf(abs(t))),
            "p_greater": float(sps.norm.sf(t)), "p_less": float(sps.norm.cdf(t))}


def mean_difference_test(r_a: pd.Series, r_b: pd.Series, lags: int | None = None,
                         periods_per_year: int = 252) -> dict:
    """HAC t-test of H0: E[r_a - r_b] <= 0 (Diebold-Mariano with loss = -return)."""
    a, b = r_a.align(r_b, join="inner")
    d = (a - b).dropna().to_numpy()
    n = len(d)
    if n < 10:
        return {"n": n, "mean_diff_ann": np.nan, "t": np.nan, "p_two_sided": np.nan,
                "p_greater": np.nan, "p_less": np.nan, "lags": 0}
    lags = newey_west_lags(n) if lags is None else lags
    lrv = float(hac_cov(d, lags)[0, 0])
    t = d.mean() / np.sqrt(max(lrv, 1e-300) / n)
    return {"n": n, "mean_diff_ann": float(d.mean() * periods_per_year), "t": float(t),
            **_p_values(t), "lags": lags}


def sharpe_difference_test(r_a: pd.Series, r_b: pd.Series, periods_per_year: int = 252,
                           lags: int | None = None) -> dict:
    """Ledoit & Wolf (2008) HAC delta-method test of H0: SR_a - SR_b <= 0."""
    a, b = r_a.align(r_b, join="inner")
    m = a.notna() & b.notna()
    a, b = a[m].to_numpy(dtype=float), b[m].to_numpy(dtype=float)
    n = len(a)
    if n < 10:
        return {"n": n, "delta_ann": np.nan, "se_ann": np.nan, "t": np.nan,
                "p_two_sided": np.nan, "p_greater": np.nan, "p_less": np.nan, "lags": 0}
    y = np.column_stack([a, b, a ** 2, b ** 2])
    mu_a, mu_b, g_a, g_b = y.mean(axis=0)
    va, vb = g_a - mu_a ** 2, g_b - mu_b ** 2
    if va <= 0 or vb <= 0:
        return {"n": n, "delta_ann": np.nan, "se_ann": np.nan, "t": np.nan,
                "p_two_sided": np.nan, "p_greater": np.nan, "p_less": np.nan, "lags": 0}
    grad = np.array([g_a / va ** 1.5, -g_b / vb ** 1.5,
                     -mu_a / (2 * va ** 1.5), mu_b / (2 * vb ** 1.5)])
    lags = newey_west_lags(n) if lags is None else lags
    psi = hac_cov(y, lags)
    se = float(np.sqrt(max(grad @ psi @ grad, 1e-300) / n))
    delta = mu_a / np.sqrt(va) - mu_b / np.sqrt(vb)
    t = delta / se
    root = np.sqrt(periods_per_year)
    return {"n": n, "sharpe_a": float(mu_a / np.sqrt(va) * root),
            "sharpe_b": float(mu_b / np.sqrt(vb) * root),
            "delta_ann": float(delta * root), "se_ann": se * root, "t": float(t),
            **_p_values(t), "lags": lags}


# ---------------------------------------------------------------------------
# Stationary bootstrap
# ---------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) circular stationary bootstrap index vector."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=np.int64)
    filled = 0
    while filled < n:
        start = int(rng.integers(0, n))
        length = int(rng.geometric(p))
        take = min(length, n - filled)
        idx[filled: filled + take] = (start + np.arange(take)) % n
        filled += take
    return idx


def _stat_fn(stat, periods_per_year: int):
    if callable(stat):
        return stat
    if stat == "sharpe":
        return lambda r: sharpe_ratio(r, periods_per_year)
    if stat == "max_dd":
        return max_drawdown
    if stat == "ann_return":
        return lambda r: float(np.prod(1 + r) ** (periods_per_year / len(r)) - 1)
    if stat == "mean":
        return lambda r: float(np.mean(r) * periods_per_year)
    raise ValueError(f"unknown statistic {stat!r}")


def bootstrap_ci(returns: pd.Series, stat="sharpe", periods_per_year: int = 252,
                 n_reps: int = 2000, mean_block: float = 20.0, seed: int = 42,
                 ci: float = 0.95) -> dict:
    r = returns.dropna().to_numpy(dtype=float)
    fn = _stat_fn(stat, periods_per_year)
    rng = np.random.default_rng(seed)
    boot = np.array([fn(r[stationary_bootstrap_indices(len(r), mean_block, rng)])
                     for _ in range(n_reps)])
    lo, hi = np.percentile(boot, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return {"metric": stat if isinstance(stat, str) else getattr(stat, "__name__", "stat"),
            "observed": float(fn(r)), "ci_lower": float(lo), "ci_upper": float(hi),
            "std_err": float(boot.std(ddof=1)), "n_reps": n_reps}


def bootstrap_sharpe_difference(r_a: pd.Series, r_b: pd.Series, periods_per_year: int = 252,
                                n_reps: int = 2000, mean_block: float = 20.0,
                                seed: int = 42) -> dict:
    """Joint stationary bootstrap of SR_a - SR_b; p-value for H0: difference <= 0."""
    a, b = r_a.align(r_b, join="inner")
    m = a.notna() & b.notna()
    a, b = a[m].to_numpy(dtype=float), b[m].to_numpy(dtype=float)
    n = len(a)
    obs = sharpe_ratio(a, periods_per_year) - sharpe_ratio(b, periods_per_year)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_reps)
    for i in range(n_reps):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        boot[i] = sharpe_ratio(a[idx], periods_per_year) - sharpe_ratio(b[idx], periods_per_year)
    centred = boot - obs
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": n, "delta_ann": float(obs), "ci_lower": float(lo), "ci_upper": float(hi),
            "p_greater": float(np.mean(centred >= obs)),
            "p_two_sided": float(np.mean(np.abs(centred) >= abs(obs))), "n_reps": n_reps}


# ---------------------------------------------------------------------------
# Per-period performance differentials for the Reality Check / SPA
# ---------------------------------------------------------------------------
def performance_differentials(R: pd.DataFrame, bench: pd.Series, kind: str = "return",
                              gamma: float = 5.0, periods_per_year: int = 252) -> pd.DataFrame:
    """T x K frame of d_{k,t}, one of

    - "return":  r_k - r_b                              (mean = excess return)
    - "utility": mean-variance utility differential with risk aversion gamma,
                 u(r) = r - (gamma / 2) r^2, so a strategy that earns the same
                 return at lower variance scores positive
    - "alpha":   r_k - beta_k r_b, beta_k the full-sample OLS slope, so the mean
                 is the strategy's alpha on the benchmark (the standard market-
                 timing test); note beta_k is estimated once on the sample

    The Reality Check and SPA are valid for any per-period loss, so each kind
    yields a family-wise test of a different claim.
    """
    b = bench.reindex(R.index)
    m = R.notna().all(axis=1) & b.notna()
    R, b = R[m], b[m]
    if kind == "return":
        return R.sub(b, axis=0)
    if kind == "utility":
        u = lambda x: x - (gamma / 2.0) * x ** 2
        return u(R).sub(u(b), axis=0)
    if kind == "alpha":
        bc = b - b.mean()
        betas = (R.sub(R.mean(), axis=1).mul(bc, axis=0)).sum() / float((bc ** 2).sum())
        return R - np.outer(b.to_numpy(), betas.to_numpy())
    raise ValueError(kind)


def alpha_test(r: pd.Series, bench: pd.Series, lags: int | None = None,
               periods_per_year: int = 252) -> dict:
    """HAC test of the intercept in r_t = alpha + beta r_b,t + e_t."""
    a, b = r.align(bench, join="inner")
    m = a.notna() & b.notna()
    y, x = a[m].to_numpy(dtype=float), b[m].to_numpy(dtype=float)
    n = len(y)
    if n < 10:
        return {"n": n, "alpha_ann": np.nan, "beta": np.nan, "t": np.nan, "p_greater": np.nan,
                "p_two_sided": np.nan, "lags": 0}
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    lags = newey_west_lags(n) if lags is None else lags
    Q_inv = np.linalg.pinv(X.T @ X)
    V = Q_inv @ (hac_cov(X * u[:, None], lags) * n) @ Q_inv
    t = beta[0] / np.sqrt(max(V[0, 0], 1e-300))
    return {"n": n, "alpha_ann": float(beta[0] * periods_per_year), "beta": float(beta[1]),
            "t": float(t), "p_greater": float(sps.norm.sf(t)),
            "p_two_sided": float(2 * sps.norm.sf(abs(t))), "lags": lags}


# ---------------------------------------------------------------------------
# Reality Check / SPA over a family of configurations
# ---------------------------------------------------------------------------
def reality_check_spa(diff: pd.DataFrame, n_reps: int = 2000, mean_block: float = 20.0,
                      seed: int = 42, periods_per_year: int = 252) -> dict:
    """White's Reality Check and Hansen's SPA for H0: no configuration beats
    the benchmark in expectation.

    `diff` is a T x K frame of per-period performance differentials
    d_{k,t} = r_{k,t} - r_{bench,t}.  Returns the test statistics, p-values for
    RC and the three SPA variants (lower, consistent, upper), the per-config
    naive t-statistics, and the identity of the best configuration.
    """
    D = diff.dropna(how="any").to_numpy(dtype=float)
    n, k = D.shape
    dbar = D.mean(axis=0)
    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_reps, k))
    for i in range(n_reps):
        boot_means[i] = D[stationary_bootstrap_indices(n, mean_block, rng)].mean(axis=0)
    omega = np.sqrt(n) * boot_means.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, 1e-300)

    # Reality Check (White 2000), un-studentised
    t_rc = np.sqrt(n) * dbar.max()
    v_rc = np.sqrt(n) * (boot_means - dbar).max(axis=1)
    p_rc = float(np.mean(v_rc >= t_rc))

    # SPA (Hansen 2005), studentised with three recentring rules
    t_k = np.sqrt(n) * dbar / omega
    t_spa = max(0.0, float(t_k.max()))
    a_k = (omega / np.sqrt(n)) * np.sqrt(2 * np.log(np.log(max(n, 3))))
    g = {"lower": np.maximum(dbar, 0.0),
         "consistent": np.where(dbar >= -a_k, dbar, 0.0),
         "upper": dbar}
    p_spa = {}
    for name, centre in g.items():
        z = np.sqrt(n) * (boot_means - centre) / omega
        v = np.maximum(0.0, z.max(axis=1))
        p_spa[name] = float(np.mean(v >= t_spa))

    best = int(np.argmax(dbar))
    return {"n": n, "k": k, "t_rc": float(t_rc), "p_rc": p_rc, "t_spa": t_spa,
            "p_spa_lower": p_spa["lower"], "p_spa_consistent": p_spa["consistent"],
            "p_spa_upper": p_spa["upper"],
            "best_config": str(diff.columns[best]),
            "best_mean_diff_ann": float(dbar[best] * periods_per_year),
            "best_naive_t": float(t_k[best]),
            "best_naive_p": float(sps.norm.sf(t_k[best])),
            "n_configs_positive": int((dbar > 0).sum()), "n_reps": n_reps}


def holm_bonferroni(pvals: dict, alpha: float = 0.05) -> pd.DataFrame:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    rows, prev = [], 0.0
    for i, (label, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        rows.append({"comparison": label, "p_raw": p, "p_holm": adj, "reject": adj < alpha})
    return pd.DataFrame(rows)
