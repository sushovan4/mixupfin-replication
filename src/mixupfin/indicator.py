"""Does the stress score carry predictive content beyond standard risk measures?

Targets are forward-looking risk outcomes: log realised volatility over the
next h periods, the maximum drawdown over the next h periods, and a crash
indicator (forward drawdown in its worst decile).  Controls are the quantities
a sceptic would say the stress score proxies for: trailing realised volatility
at two horizons, the drawdown from the trailing one-year high, the Golden
Cross state, and (where available) the VIX.

Inference: Newey-West HAC with h lags for overlapping targets; nested
out-of-sample R^2 with the Clark & West (2007) adjusted test; AUC for the
crash indicator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .benchmarks import golden_cross, realised_vol
from .stats import hac_cov


# ---------------------------------------------------------------------------
def ols_hac(y: np.ndarray, X: np.ndarray, lags: int) -> dict:
    """OLS with an intercept and Bartlett HAC standard errors."""
    n = len(y)
    Xc = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    u = y - Xc @ beta
    Q_inv = np.linalg.pinv(Xc.T @ Xc)
    S = hac_cov(Xc * u[:, None], lags) * n
    V = Q_inv @ S @ Q_inv
    se = np.sqrt(np.diag(V))
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((u ** 2).sum()) / tss if tss > 0 else 0.0
    k = Xc.shape[1]
    adj = 1 - (1 - r2) * (n - 1) / (n - k) if n > k else r2
    return {"beta": beta, "se": se, "t": beta / se, "r2": r2, "adj_r2": adj, "n": n, "resid": u}


def clark_west(y, f_restricted, f_full, lags: int) -> dict:
    """Clark & West (2007) test that the larger nested model forecasts better."""
    f = (y - f_restricted) ** 2 - ((y - f_full) ** 2 - (f_restricted - f_full) ** 2)
    n = len(f)
    lrv = float(hac_cov(f, lags)[0, 0])
    t = f.mean() / np.sqrt(max(lrv, 1e-300) / n)
    return {"cw_t": float(t), "cw_p": float(sps.norm.sf(t))}


def oos_r2_nested(y: np.ndarray, X_r: np.ndarray, X_f: np.ndarray, horizon: int,
                  burn_in: int, lags: int, step: int = 21) -> dict:
    """Expanding-window forecasts; the fit at time t uses observations whose
    targets are fully realised (<= t - horizon).  Models are refit every `step`."""
    n = len(y)
    pred_r = np.full(n, np.nan)
    pred_f = np.full(n, np.nan)
    beta_r = beta_f = None
    for t in range(burn_in, n):
        end = t - horizon
        if end < 30:
            continue
        if beta_r is None or (t - burn_in) % step == 0:
            Ar = np.column_stack([np.ones(end), X_r[:end]])
            Af = np.column_stack([np.ones(end), X_f[:end]])
            beta_r, *_ = np.linalg.lstsq(Ar, y[:end], rcond=None)
            beta_f, *_ = np.linalg.lstsq(Af, y[:end], rcond=None)
        pred_r[t] = beta_r[0] + X_r[t] @ beta_r[1:]
        pred_f[t] = beta_f[0] + X_f[t] @ beta_f[1:]
    m = np.isfinite(pred_r) & np.isfinite(pred_f)
    yy, pr, pf = y[m], pred_r[m], pred_f[m]
    sse_r, sse_f = ((yy - pr) ** 2).sum(), ((yy - pf) ** 2).sum()
    out = {"n_oos": int(m.sum()), "r2_oos": float(1 - sse_f / sse_r) if sse_r > 0 else np.nan}
    out.update(clark_west(yy, pr, pf, lags))
    return out


def auc(score: np.ndarray, event: np.ndarray) -> float:
    s, e = np.asarray(score, float), np.asarray(event, bool)
    if e.all() or (~e).all():
        return np.nan
    ranks = sps.rankdata(s)
    n1, n0 = e.sum(), (~e).sum()
    return float((ranks[e].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------------------
def build_frame(prices: pd.Series, stress: pd.Series, horizon: int, periods_per_year: int,
                extra_controls: pd.DataFrame | None = None, fast: int = 50, slow: int = 200,
                dd_lookback: int = 252) -> pd.DataFrame:
    r = prices.pct_change()
    df = pd.DataFrame(index=prices.index)
    df["stress"] = stress.reindex(prices.index)
    df["log_rv20"] = np.log(realised_vol(prices, 20, periods_per_year))
    df["log_rv60"] = np.log(realised_vol(prices, 60, periods_per_year))
    df["dd_high"] = 1.0 - prices / prices.rolling(dd_lookback, min_periods=1).max()
    df["ma_above"] = golden_cross(prices, fast, slow)
    if extra_controls is not None:
        for c in extra_controls.columns:
            df[c] = extra_controls[c].reindex(prices.index).ffill()
    # forward targets: realised vol and max drawdown over (t, t+h]
    fwd_rv = r.shift(-1).rolling(horizon).std().shift(-(horizon - 1)) * np.sqrt(periods_per_year)
    df["fwd_log_rv"] = np.log(fwd_rv)
    wealth = (1 + r.fillna(0)).cumprod()
    fwd_min = wealth.shift(-1).rolling(horizon).min().shift(-(horizon - 1))
    df["fwd_dd"] = 1.0 - fwd_min / wealth
    df["fwd_ret"] = prices.shift(-horizon) / prices - 1
    return df.replace([np.inf, -np.inf], np.nan)


def indicator_analysis(prices: pd.Series, stress: pd.Series, periods_per_year: int = 252,
                       horizons=(21, 63), extra_controls: pd.DataFrame | None = None,
                       burn_in: int = 756, crash_quantile: float = 0.10) -> dict:
    base_controls = ["log_rv20", "log_rv60", "dd_high", "ma_above"]
    if extra_controls is not None:
        base_controls += list(extra_controls.columns)
    reg_rows, oos_rows, auc_rows = [], [], []
    for h in horizons:
        df = build_frame(prices, stress, h, periods_per_year, extra_controls)
        df = df.dropna(subset=["stress"] + base_controls)
        for target in ("fwd_log_rv", "fwd_dd"):
            d = df.dropna(subset=[target])
            y = d[target].to_numpy()
            S = d[["stress"]].to_numpy()
            C = d[base_controls].to_numpy()
            lags = h
            uni = ols_hac(y, S, lags)
            ctrl = ols_hac(y, C, lags)
            full = ols_hac(y, np.column_stack([S, C]), lags)
            for spec, res, pos in (("stress only", uni, 1), ("stress + controls", full, 1)):
                reg_rows.append({"horizon": h, "target": target, "spec": spec,
                                 "coef_stress": float(res["beta"][pos]), "t_stress": float(res["t"][pos]),
                                 "p_stress": float(2 * sps.norm.sf(abs(res["t"][pos]))),
                                 "adj_r2": res["adj_r2"], "n": res["n"]})
            reg_rows.append({"horizon": h, "target": target, "spec": "controls only",
                             "coef_stress": np.nan, "t_stress": np.nan, "p_stress": np.nan,
                             "adj_r2": ctrl["adj_r2"], "n": ctrl["n"]})
            reg_rows[-2]["delta_adj_r2_vs_controls"] = full["adj_r2"] - ctrl["adj_r2"]
            o = oos_r2_nested(y, C, np.column_stack([S, C]), h, burn_in, lags)
            oos_rows.append({"horizon": h, "target": target, **o})
        d = df.dropna(subset=["fwd_dd"])
        thresh = d["fwd_dd"].quantile(1 - crash_quantile)
        event = (d["fwd_dd"] >= thresh).to_numpy()
        for name in ("stress", "log_rv20", "dd_high"):
            auc_rows.append({"horizon": h, "predictor": name, "crash_threshold_dd": float(thresh),
                             "n_events": int(event.sum()), "auc": auc(d[name].to_numpy(), event)})
        # stress orthogonal to the controls: the part a volatility sceptic cannot explain
        proj = ols_hac(d["stress"].to_numpy(), d[base_controls].to_numpy(), 0)
        auc_rows.append({"horizon": h, "predictor": "stress | controls", "crash_threshold_dd": float(thresh),
                         "n_events": int(event.sum()), "auc": auc(proj["resid"], event)})
    return {"regressions": pd.DataFrame(reg_rows), "oos": pd.DataFrame(oos_rows),
            "auc": pd.DataFrame(auc_rows)}
