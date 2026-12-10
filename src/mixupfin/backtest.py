"""Net returns, costs, trade counts and performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_KEYS = ("ann_return", "sharpe", "sortino", "max_dd", "calmar", "volatility",
               "win_rate", "positive_months", "total_return", "n_periods")


def portfolio_returns(prices: pd.Series, positions: pd.Series,
                      transaction_cost: float = 0.0005) -> pd.Series:
    """Net simple returns.  Position set at the close of t earns the return of
    t+1; the one-way cost on |delta position| is charged on the same day the
    new exposure is first held, so cost and PnL are aligned."""
    ret = prices.pct_change()
    pos, ret = positions.align(ret, join="inner")
    pos = pos.astype(float).fillna(0.0)
    gross = pos.shift(1) * ret
    delta = pos.diff()
    delta.iloc[0] = pos.iloc[0]                 # the opening trade from flat
    cost = transaction_cost * delta.abs().shift(1)
    net = (gross - cost).dropna()
    net.name = "portfolio_return"
    return net


def count_trades(positions: pd.Series) -> dict:
    pos = positions.fillna(0.0)
    prev = pos.shift(1).fillna(0.0)
    entries = int(((pos != 0) & (prev == 0)).sum())
    exits = int(((pos == 0) & (prev != 0)).sum())
    return {"n_entries": entries, "n_exits": exits, "n_signals": entries + exits,
            "n_round_trips": entries,
            "turnover": float(pos.diff().abs().fillna(0.0).sum()),
            "time_invested": float((pos > 0).mean()) if len(pos) else 0.0,
            "avg_exposure": float(pos.mean()) if len(pos) else 0.0}


def sharpe_ratio(r: np.ndarray, periods_per_year: int = 252, rf: float = 0.0) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    ex = r - rf / periods_per_year
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return 0.0
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    return float(((wealth - peak) / peak).min())


def performance_metrics(returns: pd.Series, risk_free_rate: float = 0.0,
                        periods_per_year: int = 252) -> dict:
    """Sharpe and Sortino share the annualised arithmetic excess-mean numerator;
    the annual return is geometric."""
    if returns is None or len(returns) == 0 or returns.isna().all():
        return {k: 0.0 for k in METRIC_KEYS} | {"n_periods": 0}
    r = returns.dropna()
    n_years = len(r) / periods_per_year
    total = float((1 + r).prod())
    ann_return = total ** (1 / n_years) - 1 if n_years > 0 else 0.0
    excess = r - risk_free_rate / periods_per_year
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else 0.0
    ann_excess = float(excess.mean() * periods_per_year)
    sharpe = ann_excess / vol if vol > 0 else 0.0
    downside = excess[excess < 0]
    ds = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else 0.0
    sortino = ann_excess / ds if ds > 0 else 0.0
    mdd = max_drawdown(r.to_numpy())
    calmar = ann_return / abs(mdd) if mdd != 0 else 0.0
    active = r[r != 0]
    win_rate = float((active > 0).mean()) if len(active) else 0.0
    monthly = r.resample("ME").apply(lambda x: float((1 + x).prod() - 1))
    pos_months = float((monthly > 0).mean()) if len(monthly) else 0.0
    return {"ann_return": float(ann_return), "sharpe": float(sharpe), "sortino": float(sortino),
            "max_dd": mdd, "calmar": float(calmar), "volatility": vol, "win_rate": win_rate,
            "positive_months": pos_months, "total_return": total - 1, "n_periods": int(len(r))}


def run_backtest(prices: pd.Series, positions: pd.Series, transaction_cost: float = 0.0005,
                 risk_free_rate: float = 0.0, periods_per_year: int = 252,
                 name: str = "Strategy") -> dict:
    returns = portfolio_returns(prices, positions, transaction_cost)
    return {"name": name, **performance_metrics(returns, risk_free_rate, periods_per_year),
            **count_trades(positions.reindex(returns.index).fillna(0.0)),
            "returns": returns, "cumulative": (1 + returns).cumprod()}


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    drop = {"returns", "cumulative", "name"}
    return pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk not in drop}
                         for k, v in results.items()}).T
