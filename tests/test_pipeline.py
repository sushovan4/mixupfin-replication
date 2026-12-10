import pytest

from mixupfin.config import smoke_config
from mixupfin.data import synthetic_price_series
from mixupfin import pipeline


@pytest.mark.slow
def test_end_to_end_on_synthetic_prices(tmp_path):
    cfg, asset = smoke_config()
    cfg.results_dir = str(tmp_path / "res")
    prices = synthetic_price_series(900, seed=7)
    bt = pipeline.stage_backtest(prices, cfg, asset, n_jobs=2, make_plots=False)
    assert bt["scored"]["stress"].between(0, 1).all()
    grid = pipeline.stage_grid(prices, cfg, asset, n_jobs=2, make_plots=False)
    assert len(grid.metrics) == 8 and grid.positions.shape == (900, 8)
    wf = pipeline.stage_walkforward(prices, cfg, asset, grid, bt, make_plots=False)
    assert wf["wf"]["n_refits"] >= 1 and "Walk-forward" in wf["summary"].index
    inf = pipeline.stage_inference(prices, cfg, asset, bt, grid, make_plots=False)
    assert 0 <= inf["snooping"]["Golden Cross"]["p_rc"] <= 1
    assert (tmp_path / "res" / "synth" / "tables" / "walkforward_summary.csv").exists()
