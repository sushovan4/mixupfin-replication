import numpy as np
import pandas as pd

from mixupfin.strategy import golden_cross_signal, positions, sizing


def test_sizing_closed_form():
    assert np.allclose(sizing([0.1, 0.3, 0.45, 0.6, 0.9], 0.3, 0.6), [1.0, 1.0, 0.5, 0.0, 0.0])


def _prices():
    idx = pd.bdate_range("2020-01-01", periods=400)
    t = np.arange(400)
    px = 100 + 20 * np.sin(t / 40.0) + t * 0.05
    return pd.Series(px, index=idx)


def test_event_rule_does_not_reenter_after_stress_exit_but_state_rule_does():
    px = _prices()
    sig = golden_cross_signal(px, 10, 30)
    first_gc = sig.index[sig["gc"] == 1][0]
    stress = pd.Series(0.0, index=px.index)
    loc = px.index.get_loc(first_gc)
    stress.iloc[loc + 5: loc + 10] = 0.9           # spike after entry
    ev = positions(px, stress, 10, 30, 0.3, 0.6, rule="event")
    st = positions(px, stress, 10, 30, 0.3, 0.6, rule="state")
    assert ev["position"].iloc[loc] == 1.0 and ev["position"].iloc[loc + 7] == 0.0
    # event rule stays flat after the spike until the next crossover
    nxt = sig.index[(sig["gc"] == 1) | (sig["dc"] == 1)]
    nxt = nxt[nxt > first_gc][0]
    assert (ev["position"].loc[px.index[loc + 10]: nxt - pd.Timedelta(days=1)] == 0).all()
    # state rule re-enters as soon as stress subsides, while MA_fast > MA_slow
    after = px.index[loc + 12]
    assert st["position"].loc[after] == float(sig.loc[after, "ma_above"])
    assert ev["position"].between(0, 1).all() and st["position"].between(0, 1).all()


def test_suppressed_crossover_counted():
    px = _prices()
    sig = golden_cross_signal(px, 10, 30)
    stress = pd.Series(0.95, index=px.index)
    ev = positions(px, stress, 10, 30, 0.3, 0.6, rule="event")
    assert ev.attrs["n_suppressed_gc"] == int(sig["gc"].sum()) and (ev["position"] == 0).all()
