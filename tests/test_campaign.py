import json

import numpy as np
import pandas as pd
import pytest

from mixupfin import campaign as C


def test_recursive_forecast_matches_batch_ols_and_is_causal():
    rng = np.random.default_rng(0)
    n, h = 400, 21
    X = rng.normal(size=(n, 2))
    y = 0.5 + X @ np.array([1.0, -2.0]) + rng.normal(size=n)
    pred = C.recursive_forecasts(y, {"m": X}, h, burn_in=100)["m"]
    t = 250
    A = np.column_stack([np.ones(t - h + 1), X[: t - h + 1]])
    beta, *_ = np.linalg.lstsq(A, y[: t - h + 1], rcond=None)
    assert pred[t] == pytest.approx(beta[0] + X[t] @ beta[1:], rel=1e-9)
    # changing anything after the forecast origin (or targets not yet observed) leaves it unchanged
    y2, X2 = y.copy(), X.copy()
    y2[t - h + 1:] += 100.0
    X2[t + 1:] += 100.0
    assert C.recursive_forecasts(y2, {"m": X2}, h, burn_in=100)["m"][t] == pytest.approx(pred[t])
    assert np.isnan(pred[:100]).all()


def test_transform_is_causal_and_bounded():
    x = pd.Series(np.random.default_rng(1).normal(size=300))
    a = C.transform(x)
    x2 = x.copy(); x2.iloc[200:] *= 50
    b = C.transform(x2)
    assert np.allclose(a.iloc[:200], b.iloc[:200])
    assert a.between(0, 1).all()


def test_isolated_signals_landscape_and_empty():
    d1 = np.array([[0.3, 0.9], [0.5, 0.7], [0.2, 0.4]])
    out = C.isolated_signals(np.zeros((1, 2)), d1)
    assert out["PL1"] == pytest.approx(0.11)          # sum of triangle areas
    assert out["PENT"] > 0
    empty = C.isolated_signals(np.zeros((1, 2)), np.zeros((0, 2)))
    assert empty["PL1"] == 0.0 and empty["PL2"] == 0.0


def test_cw_differential_zero_when_models_identical():
    y = np.random.default_rng(2).normal(size=50)
    f = np.random.default_rng(3).normal(size=50)
    assert np.allclose(C.cw_differential(y, f, f), 0.0)


def test_holm_ordering():
    out = C.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"]["p_holm"] == pytest.approx(0.03)
    assert out["c"]["p_holm"] == pytest.approx(0.06)
    assert out["b"]["p_holm"] == pytest.approx(0.06)
    assert out["a"]["reject"] and not out["b"]["reject"]


def test_confirmatory_sets_are_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CAMPAIGN", tmp_path)
    (tmp_path / "PREREGISTRATION.md").write_text("plan")
    with pytest.raises(SystemExit):
        C.assert_frozen()
    import hashlib
    (tmp_path / "FROZEN.json").write_text(json.dumps({"sha256": hashlib.sha256(b"plan").hexdigest()}))
    C.assert_frozen()
    (tmp_path / "PREREGISTRATION.md").write_text("plan edited")
    with pytest.raises(SystemExit):
        C.assert_frozen()


def test_rolling_mp1_matches_direct_computation():
    from mixupfin.config import Config
    from mixupfin.mixup import mixup_barcode_distance
    from mixupfin.stress import StressParams, embed_and_persist
    cfg = Config()
    p = StressParams.from_config(cfg, cfg.assets["spy"], window=30, dimension=2, delay=1)
    rng = np.random.default_rng(4)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 155))),
                   index=pd.bdate_range("2020-01-01", periods=155))
    s = C.compute_mp1_rolling(px, p, lag=40, n_jobs=1)
    v = px.to_numpy()
    e = len(v)
    ref = embed_and_persist(v[e - 40 - 30: e - 40], p)["cloud"]
    cur = embed_and_persist(v[e - 30: e], p)["cloud"]
    assert s.iloc[-1] == pytest.approx(mixup_barcode_distance(ref, cur, p.max_edge_length, eps0=p.mixup_eps))
    assert s.index[0] == px.index[p.min_history - 1]      # starts once both windows exist


def test_frozen_code_change_requires_logged_deviation(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(C, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "PREREGISTRATION.md").write_text("plan")
    (tmp_path / "code.py").write_text("v1")
    rec = {"sha256": hashlib.sha256(b"plan").hexdigest(),
           "files": {"code.py": hashlib.sha256(b"v1").hexdigest()}}
    (tmp_path / "FROZEN.json").write_text(json.dumps(rec))
    C.assert_frozen()
    (tmp_path / "code.py").write_text("v2")
    with pytest.raises(SystemExit):
        C.assert_frozen()
    (tmp_path / "DEVIATIONS.md").write_text("fix: " + hashlib.sha256(b"v2").hexdigest())
    C.assert_frozen()
