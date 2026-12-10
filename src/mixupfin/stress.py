"""Topological stress components and the composite score S(t).

Expensive raw components (Ripser + mixup per day) are separated from scoring
(weights, causal min-max, smoothing), so weight and threshold sweeps reuse one
component frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import AssetConfig, Config
from .mixup import mixup_barcode_distance
from .topology import (compute_persistence, diagram_summary, persistence_entropy,
                       subsample_cloud, takens_embedding, wasserstein_distance)


@dataclass(frozen=True)
class StressParams:
    window: int
    dimension: int
    delay: int
    max_points: int = 28
    ref_length: int = 120
    max_edge_length: float = 2.5
    subsample_seed: int = 0
    mixup_eps: float = 1e-10

    @classmethod
    def from_config(cls, cfg: Config, asset: AssetConfig, **overrides) -> "StressParams":
        p = cls(window=asset.window, dimension=asset.dimension, delay=asset.delay,
                max_points=cfg.max_points, ref_length=cfg.ref_length,
                max_edge_length=cfg.max_edge_length, subsample_seed=cfg.subsample_seed,
                mixup_eps=cfg.mixup_eps)
        return replace(p, **overrides) if overrides else p

    @property
    def min_history(self) -> int:
        return self.ref_length + self.window

    def tag(self) -> str:
        return f"w{self.window}_d{self.dimension}_t{self.delay}"


@dataclass
class Reference:
    cloud: np.ndarray
    dgm0: np.ndarray
    dgm1: np.ndarray
    entropy_h1: float
    start: int           # index of the first observation in the reference window
    end: int             # one past the last


def embed_and_persist(values: np.ndarray, p: StressParams) -> dict:
    cloud = takens_embedding(values, p.dimension, p.delay, normalise=True)
    cloud = subsample_cloud(cloud, p.max_points, seed=p.subsample_seed)
    res = compute_persistence(cloud, max_dim=1, max_edge_length=p.max_edge_length)
    res["cloud"] = cloud
    return res


def build_reference(values: np.ndarray, p: StressParams) -> Reference:
    """The reference cloud is the middle `window`-day window of the opening
    `ref_length + window` observations (there are ref_length + 1 such windows)."""
    values = np.asarray(values, dtype=float)
    if len(values) < p.min_history:
        raise ValueError(f"Need at least {p.min_history} observations, got {len(values)}.")
    mid = (p.ref_length + 1) // 2
    seg = values[mid: mid + p.window]
    res = embed_and_persist(seg, p)
    return Reference(res["cloud"], res["dgm0"], res["dgm1"],
                     persistence_entropy(res["dgm1"]), mid, mid + p.window)


def day_components(values_slice: np.ndarray, ref: Reference, p: StressParams) -> dict:
    """Raw stress components of one window against the reference."""
    res = embed_and_persist(values_slice, p)
    h0_dist = wasserstein_distance(ref.dgm0, res["dgm0"])
    h1_mixup = mixup_barcode_distance(ref.cloud, res["cloud"], p.max_edge_length,
                                      eps0=p.mixup_eps)
    ent_div = abs(persistence_entropy(res["dgm1"]) - ref.entropy_h1)
    return {"h0_dist": h0_dist, "h1_mixup": h1_mixup, "ent_div": ent_div,
            **diagram_summary(res["dgm0"], res["dgm1"])}


def compute_components(prices: pd.Series, p: StressParams, n_jobs: int = 1,
                       verbose: bool = False) -> pd.DataFrame:
    """Daily raw components from the first date with a full history onward."""
    values = prices.to_numpy(dtype=float)
    n = len(values)
    if n < p.min_history + 1:
        raise ValueError(f"Series too short ({n}); need > {p.min_history}.")
    ref = build_reference(values, p)
    ends = range(p.min_history, n + 1)
    slices = [values[e - p.window: e] for e in ends]
    if n_jobs == 1:
        it = slices
        if verbose:
            try:
                from tqdm import tqdm
                it = tqdm(slices, desc=f"stress {p.tag()}", unit="day")
            except ImportError:
                pass
        records = [day_components(s, ref, p) for s in it]
    else:
        records = Parallel(n_jobs=n_jobs, backend="loky", verbose=5 if verbose else 0)(
            delayed(day_components)(s, ref, p) for s in slices)
    df = pd.DataFrame(records)
    df.index = pd.DatetimeIndex([prices.index[e - 1] for e in ends], name="date")
    df.attrs["params"] = p
    df.attrs["reference"] = (str(prices.index[ref.start].date()),
                             str(prices.index[ref.end - 1].date()))
    return df


def score_components(components: pd.DataFrame, weights=(0.45, 0.50, 0.05),
                     smooth_window: int = 30) -> pd.DataFrame:
    """Components -> S(t).  Causal expanding min-max, weighted sum, trailing
    mean, clip to [0, 1].  Pure and cheap."""
    df = components.copy()
    for raw, norm in (("h0_dist", "h0_norm"), ("h1_mixup", "h1_norm"), ("ent_div", "ent_norm")):
        lo = df[raw].expanding().min()
        rng = (df[raw].expanding().max() - lo).replace(0, 1.0)
        df[norm] = ((df[raw] - lo) / rng).clip(0, 1)
    w0, w1, w2 = weights
    df["s_raw"] = w0 * df["h0_norm"] + w1 * df["h1_norm"] + w2 * df["ent_norm"]
    df["s_smooth"] = df["s_raw"].rolling(smooth_window, min_periods=1).mean()
    df["stress"] = df["s_smooth"].clip(0, 1)
    return df
