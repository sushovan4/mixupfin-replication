import numpy as np
import pandas as pd

from mixupfin.backtest import count_trades, performance_metrics, portfolio_returns, run_backtest


def test_cost_is_charged_once_and_lagged():
    idx = pd.bdate_range("2020-01-01", periods=10)
    px = pd.Series(100.0, index=idx)
    pos = pd.Series([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], index=idx, dtype=float)
    net = portfolio_returns(px, pos, 0.0005)
    assert abs(net.sum() + 0.0005) < 1e-12
    assert net.index[net != 0][0] == idx[4]


def test_count_trades():
    idx = pd.bdate_range("2020-01-01", periods=8)
    pos = pd.Series([0, 1, 1, 0, 0, 0.5, 0.5, 0], index=idx)
    c = count_trades(pos)
    assert c["n_entries"] == 2 and c["n_exits"] == 2 and c["n_signals"] == 4
    assert abs(c["turnover"] - 3.0) < 1e-12


def test_sharpe_and_sortino_share_numerator_and_ppy_matters():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.standard_normal(504) * 0.01 + 0.0004, index=pd.bdate_range("2020-01-01", periods=504))
    m = performance_metrics(r, 0.0, 252)
    ann = r.mean() * 252
    assert abs(m["sharpe"] - ann / (r.std() * np.sqrt(252))) < 1e-10
    assert abs(m["sortino"] - ann / (r[r < 0].std() * np.sqrt(252))) < 1e-10
    m365 = performance_metrics(r, 0.0, 365)
    assert abs(m365["sharpe"] / m["sharpe"] - np.sqrt(365 / 252)) < 1e-9


def test_run_backtest_buy_and_hold_total_return():
    idx = pd.bdate_range("2020-01-01", periods=5)
    px = pd.Series([100, 110, 99, 120, 130.0], index=idx)
    res = run_backtest(px, pd.Series(1.0, index=idx), 0.0, 0.0, 252)
    assert abs(res["total_return"] - 0.30) < 1e-12
    assert res["n_round_trips"] == 1          # the opening trade from flat counts as an entry
