"""Configuration: one frozen record of every parameter that produced a result.

`Config` holds the methodology (embedding, stress score, strategy, costs, tests);
`AssetConfig` holds what differs per asset.  `periods_per_year` is per asset so
Bitcoin (traded 365 days a year) is annualised correctly.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class AssetConfig:
    key: str
    ticker: str
    name: str
    start: str
    end: str
    window: int               # current-window length w (observations)
    dimension: int            # Takens embedding dimension d
    delay: int                # Takens delay tau
    periods_per_year: int = 252


# The two assets reported in arXiv:2610.12396v1.  Embedding parameters are the
# in-sample Sharpe argmax over the 72-point grid (Appendix A of the paper).
PAPER_ASSETS = {
    "spy": AssetConfig("spy", "SPY", "S&P 500 ETF", "2010-01-01", "2024-12-31",
                       window=90, dimension=4, delay=3, periods_per_year=252),
    "btc": AssetConfig("btc", "BTC-USD", "Bitcoin", "2017-01-01", "2024-12-31",
                       window=60, dimension=4, delay=2, periods_per_year=365),
}

# Candidate additional assets for the revision.  Embedding parameters are
# placeholders (the SPY values) until a grid run selects them.
EXTRA_ASSETS = {
    "spy_long": AssetConfig("spy_long", "SPY", "S&P 500 ETF (full history)",
                            "1993-02-01", "2024-12-31", 90, 4, 3, 252),
    "qqq": AssetConfig("qqq", "QQQ", "Nasdaq-100 ETF", "2000-01-01", "2024-12-31", 90, 4, 3, 252),
    "iwm": AssetConfig("iwm", "IWM", "Russell 2000 ETF", "2001-01-01", "2024-12-31", 90, 4, 3, 252),
    "efa": AssetConfig("efa", "EFA", "MSCI EAFE ETF", "2002-01-01", "2024-12-31", 90, 4, 3, 252),
    "eem": AssetConfig("eem", "EEM", "MSCI Emerging Markets ETF", "2004-01-01", "2024-12-31", 90, 4, 3, 252),
    "gld": AssetConfig("gld", "GLD", "Gold ETF", "2005-01-01", "2024-12-31", 90, 4, 3, 252),
    "tlt": AssetConfig("tlt", "TLT", "20+ Year Treasury ETF", "2003-01-01", "2024-12-31", 90, 4, 3, 252),
    "eth": AssetConfig("eth", "ETH-USD", "Ether", "2017-11-10", "2024-12-31", 60, 4, 2, 365),
}

ALL_ASSETS = {**PAPER_ASSETS, **EXTRA_ASSETS}


@dataclass
class Config:
    assets: dict = field(default_factory=lambda: dict(ALL_ASSETS))
    paper_assets: tuple = ("spy", "btc")
    price_col: str = "Close"
    vix_ticker: str = "^VIX"          # control in the indicator regressions (equity assets)

    # ---- embedding / homology ----------------------------------------------
    max_points: int = 28              # point-cloud subsample size
    subsample_seed: int = 0
    max_edge_length: float = 2.5      # Vietoris-Rips filtration cap
    mixup_eps: float = 1e-10          # epsilon_0 in the MP_k definition

    # ---- stress score -------------------------------------------------------
    ref_length: int = 120             # reference slice = ref_length + window
    score_weights: tuple = (0.45, 0.50, 0.05)   # (W1 on H0, MP_1, entropy)
    smooth_window: int = 30           # trailing mean on s_raw

    # ---- strategy -----------------------------------------------------------
    ma_fast: int = 50
    ma_slow: int = 200
    s_low: float = 0.30               # theta_lo
    s_high: float = 0.60              # theta_hi
    entry_rule: str = "event"         # "event" (paper) or "state"

    # ---- backtest -----------------------------------------------------------
    transaction_cost: float = 0.0005  # one-way, charged on |delta position|
    cost_grid: tuple = (0.0, 0.0005, 0.0010, 0.0025)
    risk_free_rate: float = 0.0

    # ---- parameter grid (single source of truth) ----------------------------
    grid_windows: tuple = (30, 45, 60, 90)
    grid_dimensions: tuple = (2, 3, 4)
    grid_delays: tuple = (1, 2, 3, 4, 5, 6)

    # ---- robustness sweeps --------------------------------------------------
    rob_ref_lengths: tuple = (60, 90, 120, 150, 180)
    rob_windows: tuple = (20, 30, 45, 60, 90)
    rob_weight_pct: float = 0.10
    rob_theta_lo: tuple = (0.20, 0.25, 0.30, 0.35, 0.40)
    rob_theta_hi: tuple = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)

    # ---- walk-forward selection ---------------------------------------------
    wf_burn_in_years: float = 3.0     # history before the first selection
    wf_refit: str = "YS"              # pandas offset alias for refit dates
    wf_selection_metric: str = "sharpe"

    # ---- indicator regressions ----------------------------------------------
    ind_horizons: tuple = (21, 63)
    ind_burn_in: int = 756
    ind_crash_quantile: float = 0.10

    # ---- inference ----------------------------------------------------------
    bootstrap_reps: int = 2000
    spa_gamma: float = 5.0            # risk aversion for the utility differential in RC/SPA
    block_mean_length: float = 20.0   # stationary bootstrap expected block
    bootstrap_seed: int = 42
    alpha: float = 0.05

    # ---- io -----------------------------------------------------------------
    data_dir: str = "data/raw"
    results_dir: str = "results"
    n_jobs: int = -1

    # -- helpers --------------------------------------------------------------
    def grid(self) -> list[tuple[int, int, int]]:
        return [(w, d, t) for w in self.grid_windows
                for d in self.grid_dimensions for t in self.grid_delays]

    def with_overrides(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["assets"] = {k: asdict(v) for k, v in self.assets.items()}
        return d

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=list))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = dict(d)
        assets = {k: AssetConfig(**v) for k, v in d.pop("assets", {}).items()}
        for key in ("score_weights", "cost_grid", "grid_windows", "grid_dimensions",
                    "grid_delays", "rob_ref_lengths", "rob_windows", "rob_theta_lo",
                    "rob_theta_hi", "paper_assets"):
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        cfg = cls(**d)
        if assets:
            cfg.assets = assets
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text()))


def smoke_config() -> tuple[Config, AssetConfig]:
    """Tiny configuration for fast end-to-end tests on synthetic prices."""
    asset = AssetConfig("synth", "SYNTH", "Synthetic", "2015-01-01", "2018-12-31",
                        window=25, dimension=3, delay=2, periods_per_year=252)
    cfg = Config(
        assets={"synth": asset}, paper_assets=("synth",),
        results_dir="results_smoke", ref_length=30, max_points=12, smooth_window=10,
        ma_fast=20, ma_slow=60, bootstrap_reps=60,
        grid_windows=(25, 30), grid_dimensions=(2, 3), grid_delays=(1, 2),
        rob_ref_lengths=(25, 30), rob_windows=(20, 25),
        rob_theta_lo=(0.25, 0.30), rob_theta_hi=(0.55, 0.60),
        wf_burn_in_years=0.6,
    )
    return cfg, asset
