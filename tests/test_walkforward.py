import numpy as np
import pandas as pd

from mixupfin.walkforward import config_dispersion, expanding_selection, split_sample


def _R():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=252 * 6)
    R = pd.DataFrame(rng.standard_normal((len(idx), 4)) * 0.01, index=idx,
                     columns=["w1", "w2", "w3", "w4"])
    R["w3"] += 0.004                      # dominant everywhere
    return R


def test_expanding_selection_picks_dominant_config_after_burn_in():
    R = _R()
    out = expanding_selection(R, 252, burn_in_years=2.0, freq="YS")
    assert (out["path"]["chosen"] == "w3").all()
    assert out["oos_returns"].index[0] >= R.index[0] + pd.DateOffset(years=2)
    expected = R.loc[out["oos_returns"].index, "w3"]
    assert np.allclose(out["oos_returns"].to_numpy(), expected.to_numpy())
    assert out["oos_returns"].index.is_unique and out["oos_returns"].index[-1] == R.index[-1]


def test_split_sample_and_dispersion():
    R = _R()
    s = split_sample(R, 252, 0.5)
    assert s["chosen"] == "w3" and s["test_rank_of_chosen"] == 1
    d = config_dispersion(R, 252)
    assert d.loc["w3", "sharpe"] == d["sharpe"].max() and len(d) == 4
