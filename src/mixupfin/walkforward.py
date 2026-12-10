"""Out-of-sample evaluation of the parameter-selection procedure.

Every stress series is causal (fixed opening reference, expanding min-max,
trailing mean), so the full-sample position series of each grid configuration
is a legitimate real-time signal.  The only in-sample element of the paper is
the choice of (w, d, tau) by maximising full-sample Sharpe.  We therefore test
that choice directly: at each refit date, select the configuration with the
best training-period metric using data strictly before the date, hold it until
the next refit date, and stitch the realised returns together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import performance_metrics, portfolio_returns, sharpe_ratio


def net_return_matrix(prices: pd.Series, positions: pd.DataFrame,
                      transaction_cost: float) -> pd.DataFrame:
    """T x K frame of net strategy returns, one column per configuration."""
    cols = {c: portfolio_returns(prices, positions[c], transaction_cost)
            for c in positions.columns}
    return pd.DataFrame(cols).dropna(how="all")


def _score(train: pd.DataFrame, metric: str, periods_per_year: int) -> pd.Series:
    if metric == "sharpe":
        return train.apply(lambda c: sharpe_ratio(c.to_numpy(), periods_per_year))
    if metric == "mean":
        return train.mean()
    if metric == "calmar":
        return train.apply(lambda c: performance_metrics(c, 0.0, periods_per_year)["calmar"])
    raise ValueError(metric)


def refit_dates(index: pd.DatetimeIndex, burn_in_years: float, freq: str = "YS") -> list:
    first = index[0] + pd.DateOffset(days=int(round(365.25 * burn_in_years)))
    anchors = pd.date_range(index[0].normalize(), index[-1], freq=freq)
    return [d for d in anchors if d >= first and d <= index[-1]]


def expanding_selection(R: pd.DataFrame, periods_per_year: int = 252,
                        burn_in_years: float = 3.0, freq: str = "YS",
                        metric: str = "sharpe") -> dict:
    """Expanding-window selection.  Returns stitched OOS returns, the
    selection path, and the OOS period boundaries."""
    dates = refit_dates(R.index, burn_in_years, freq)
    if not dates:
        raise ValueError("Sample too short for the requested burn-in.")
    pieces, path = [], []
    for i, d in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else R.index[-1] + pd.Timedelta(days=1)
        train = R.loc[: d - pd.Timedelta(days=1)]
        scores = _score(train, metric, periods_per_year)
        chosen = str(scores.idxmax())
        test = R.loc[(R.index >= d) & (R.index < end), chosen]
        pieces.append(test)
        path.append({"refit_date": d.date(), "chosen": chosen,
                     "train_score": float(scores.max()),
                     "train_median_score": float(scores.median()),
                     "train_n": int(len(train)), "test_n": int(len(test)),
                     "test_sharpe": sharpe_ratio(test.to_numpy(), periods_per_year)})
    oos = pd.concat(pieces).sort_index()
    oos.name = "walkforward"
    return {"oos_returns": oos, "path": pd.DataFrame(path),
            "oos_start": oos.index[0], "oos_end": oos.index[-1], "n_refits": len(dates)}


def split_sample(R: pd.DataFrame, periods_per_year: int = 252, split: float | str = 0.5,
                 metric: str = "sharpe") -> dict:
    """Select on the first part of the sample, evaluate on the second."""
    if isinstance(split, float):
        cut = R.index[int(len(R) * split)]
    else:
        cut = pd.Timestamp(split)
    train, test = R.loc[: cut - pd.Timedelta(days=1)], R.loc[cut:]
    s_train = _score(train, metric, periods_per_year)
    s_test = _score(test, metric, periods_per_year)
    chosen = str(s_train.idxmax())
    rho = float(pd.Series(s_train).corr(pd.Series(s_test), method="spearman"))
    return {"split_date": cut, "chosen": chosen,
            "train_score": float(s_train.max()), "test_score_of_chosen": float(s_test[chosen]),
            "test_score_best": float(s_test.max()), "test_score_median": float(s_test.median()),
            "test_rank_of_chosen": int((s_test > s_test[chosen]).sum() + 1),
            "rank_correlation_train_test": rho, "oos_returns": test[chosen].rename("split_sample"),
            "scores": pd.DataFrame({"train": s_train, "test": s_test})}


def config_dispersion(R: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Full-sample metric of every configuration, for the 'all configs' picture."""
    rows = {c: performance_metrics(R[c], 0.0, periods_per_year) for c in R.columns}
    return pd.DataFrame(rows).T
