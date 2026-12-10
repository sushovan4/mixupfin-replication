import numpy as np

from mixupfin.topology import (compute_persistence, local_normalise, persistence_entropy,
                               subsample_cloud, takens_embedding)
from tests.conftest import circle


def test_takens_shape_and_content():
    s = np.arange(20, dtype=float)
    cl = takens_embedding(s, dimension=3, delay=4, normalise=False)
    assert cl.shape == (12, 3) and np.allclose(cl[0], [0, 4, 8]) and np.allclose(cl[-1], [11, 15, 19])


def test_normalise_is_zscore_of_log():
    p = np.exp(np.linspace(0, 1, 50))
    z = local_normalise(p)
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-6


def test_subsample_deterministic_and_ordered():
    rng = np.random.default_rng(1)
    big = rng.standard_normal((100, 3))
    s1, s2 = subsample_cloud(big, 28, 0), subsample_cloud(big, 28, 0)
    assert np.array_equal(s1, s2) and s1.shape == (28, 3)
    assert subsample_cloud(big[:10], 28).shape == (10, 3)


def test_circle_has_one_loop_and_entropy_nonneg():
    res = compute_persistence(circle(40, dim=2), 1, 2.5)
    long_bars = res["dgm1"][(res["dgm1"][:, 1] - res["dgm1"][:, 0]) > 0.5]
    assert len(long_bars) == 1
    assert persistence_entropy(res["dgm0"]) >= 0
