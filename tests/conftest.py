import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def circle(n=30, dim=3, noise=0.0, rng=None):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(th), np.sin(th)] + [np.zeros(n)] * (dim - 2))
    if noise and rng is not None:
        pts = pts + rng.standard_normal(pts.shape) * noise
    return pts
