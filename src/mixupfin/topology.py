"""Delay embedding, Vietoris-Rips persistence (Ripser) and diagram summaries."""
from __future__ import annotations

import numpy as np


def local_normalise(prices: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Log-transform then z-score a price window (levels, not returns)."""
    prices = np.asarray(prices, dtype=float)
    shifted = prices - prices.min() + 1.0 if prices.min() <= 0 else prices
    log_p = np.log(shifted + epsilon)
    return (log_p - log_p.mean()) / (log_p.std() + epsilon)


def takens_embedding(series: np.ndarray, dimension: int = 3, delay: int = 4,
                     normalise: bool = True) -> np.ndarray:
    """x_i = [s(i), s(i+tau), ..., s(i+(d-1)tau]  in R^d."""
    series = np.asarray(series, dtype=float)
    if normalise:
        series = local_normalise(series)
    n_points = len(series) - (dimension - 1) * delay
    if n_points <= 0:
        raise ValueError(f"Window too short: T={len(series)}, d={dimension}, tau={delay}.")
    cols = [series[c * delay: c * delay + n_points] for c in range(dimension)]
    return np.column_stack(cols)


def subsample_cloud(cloud: np.ndarray, max_points: int, seed: int = 0) -> np.ndarray:
    """Uniform random subsample without replacement, kept in temporal order."""
    n = cloud.shape[0]
    if n <= max_points:
        return cloud
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_points, replace=False))
    return cloud[idx]


def _cap_inf(d: np.ndarray, cap: float) -> np.ndarray:
    d = np.asarray(d, dtype=float).reshape(-1, 2).copy()
    if d.size:
        d[~np.isfinite(d[:, 1]), 1] = cap
    return d


def compute_persistence(cloud: np.ndarray, max_dim: int = 1,
                        max_edge_length: float = 2.5) -> dict:
    """Vietoris-Rips H0/H1 via Ripser; infinite deaths capped at the threshold."""
    from ripser import ripser
    dgms = ripser(cloud, maxdim=max_dim, thresh=max_edge_length)["dgms"]
    dgm0 = _cap_inf(dgms[0] if len(dgms) > 0 else np.empty((0, 2)), max_edge_length)
    dgm1 = _cap_inf(dgms[1] if len(dgms) > 1 else np.empty((0, 2)), max_edge_length)
    return {"dgm0": dgm0, "dgm1": dgm1,
            "betti0": betti_number(dgm0), "betti1": betti_number(dgm1)}


def betti_number(dgm: np.ndarray, thresh: float = 1e-6) -> int:
    if dgm is None or dgm.size == 0:
        return 0
    return int(np.sum((dgm[:, 1] - dgm[:, 0]) > thresh))


def persistence_entropy(dgm: np.ndarray, epsilon: float = 1e-10) -> float:
    """Shannon entropy of normalised bar lifetimes."""
    if dgm is None or dgm.size == 0:
        return 0.0
    pers = dgm[:, 1] - dgm[:, 0]
    pers = pers[pers > 0]
    if len(pers) == 0:
        return 0.0
    p = pers / (pers.sum() + epsilon)
    return max(0.0, float(-np.sum(p * np.log(p + epsilon))))


def total_persistence(dgm: np.ndarray, p: float = 1.0) -> float:
    if dgm is None or dgm.size == 0:
        return 0.0
    pers = dgm[:, 1] - dgm[:, 0]
    return float(np.sum(pers[pers > 0] ** p))


def wasserstein_distance(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    """Optimal-matching 1-Wasserstein distance with Euclidean ground metric."""
    from persim import wasserstein
    return float(wasserstein(dgm_a, dgm_b))


def diagram_summary(dgm0: np.ndarray, dgm1: np.ndarray) -> dict:
    return {
        "betti0": betti_number(dgm0), "betti1": betti_number(dgm1),
        "total_pers_h1": total_persistence(dgm1),
        "entropy_h1": persistence_entropy(dgm1),
        "entropy_h0": persistence_entropy(dgm0),
        "max_pers_h0": float((dgm0[:, 1] - dgm0[:, 0]).max()) if dgm0.size else 0.0,
        "max_pers_h1": float((dgm1[:, 1] - dgm1[:, 0]).max()) if dgm1.size else 0.0,
    }
