"""The mixup barcode must agree with an independent brute-force computation of
image persistence and with the ground-truth geometries of Wagner et al."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from mixupfin.mixup import mixup_barcode_distance, mixup_triples, union_filtration
from mixupfin.topology import compute_persistence
from mixupfin.validation import image_persistence_bruteforce
from tests.conftest import circle


def _image_bars_from_triples(t):
    t = np.asarray(t).reshape(-1, 3)
    bars = t[t[:, 1] > t[:, 0]][:, [0, 1]]
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


@pytest.mark.parametrize("seed", range(8))
def test_matches_bruteforce_image_persistence(seed):
    rng = np.random.default_rng(seed)
    n_a, n_b = rng.integers(5, 8), rng.integers(3, 6)
    a = rng.standard_normal((n_a, 2))
    b = rng.standard_normal((n_b, 2)) * rng.uniform(0.3, 1.2)
    thr = 2.2
    fast = _image_bars_from_triples(mixup_triples(a, b, thr, degree=1))
    slow = image_persistence_bruteforce(a, b, thr, degree=1)
    assert fast.shape == slow.shape, (fast, slow)
    assert np.allclose(fast, slow, atol=1e-9)


def test_bruteforce_on_circle_with_interior_fill():
    rng = np.random.default_rng(1)
    a = circle(8, dim=2)
    b = rng.standard_normal((4, 2)) * 0.2
    thr = 2.5
    fast = _image_bars_from_triples(mixup_triples(a, b, thr))
    slow = image_persistence_bruteforce(a, b, thr)
    assert np.allclose(fast, slow)
    # the single loop of the octagon is killed early by the fill
    t = mixup_triples(a, b, thr)
    assert len(t) >= 1 and (t[:, 1] < t[:, 2] - 1e-9).any()


def test_wagner_ground_truth_cases():
    rng = np.random.default_rng(42)
    n = 30
    a = circle(n, dim=3)
    b_noise = a + rng.standard_normal((n, 3)) * 0.05
    r = 0.7 * np.sqrt(rng.random(n)); t = 2 * np.pi * rng.random(n)
    b_fill = np.column_stack([r * np.cos(t), r * np.sin(t), rng.standard_normal(n) * 0.05])
    b_far = np.column_stack([5 + rng.standard_normal(n) * 0.2, 5 + rng.standard_normal(n) * 0.2,
                             rng.standard_normal(n) * 0.2])
    g = np.linspace(-0.8, 0.8, 8); xx, yy = np.meshgrid(g, g); m = xx ** 2 + yy ** 2 < 0.65
    b_grid = np.column_stack([xx[m], yy[m], np.zeros(int(m.sum()))])
    cases = [(b_noise, 0.0, 0.15), (b_fill, 0.4, 1.0), (b_far, 0.0, 0.01),
             (a.copy(), 0.0, 0.01), (b_grid, 0.6, 1.0)]
    for b, lo, hi in cases:
        mp = mixup_barcode_distance(a, b, 2.5)
        assert lo <= mp <= hi, (mp, lo, hi)


def test_monotone_in_fill_density():
    rng = np.random.default_rng(0)
    a = circle(30, dim=2)
    n = 30
    fills = [np.array([[0.0, 0.0]]), rng.standard_normal((15, 2)) * 0.3,
             np.column_stack([0.7 * np.sqrt(rng.random(n)) * np.cos(2 * np.pi * rng.random(n)),
                              0.7 * np.sqrt(rng.random(n)) * np.sin(2 * np.pi * rng.random(n))])]
    mps = [mixup_barcode_distance(a, f, 2.5) for f in fills]
    assert mps[0] <= mps[1] <= mps[2]


def test_no_h1_gives_zero():
    assert mixup_barcode_distance(np.array([[-3.0, 0], [3.0, 0]]), np.array([[0.0, 0]]), 8.0) == 0.0


def test_observation2_and_bars_of_A_match_ripser():
    rng = np.random.default_rng(3)
    a = circle(24, dim=2, noise=0.03, rng=rng)
    b = rng.standard_normal((20, 2)) * 0.25
    t = mixup_triples(a, b, 2.5)
    assert (t[:, 0] <= t[:, 1] + 1e-12).all() and (t[:, 1] <= t[:, 2] + 1e-12).all()
    mine = t[(t[:, 2] - t[:, 0]) > 0][:, [0, 2]]
    mine = mine[np.lexsort((mine[:, 1], mine[:, 0]))]
    ref = compute_persistence(a, 1, 2.5)["dgm1"]
    ref = ref[np.lexsort((ref[:, 1], ref[:, 0]))]
    assert mine.shape == ref.shape and np.allclose(mine, ref, atol=1e-5)


def test_union_filtration_order_ties_A_first():
    a = np.array([[0.0, 0.0], [1.0, 0.0]])
    b = np.array([[0.0, 1.0], [1.0, 1.0]])
    simplices, filt, dims, in_a = union_filtration(a, b, 3.0, 2)
    assert np.all(np.diff(filt) >= 0)
    # at f == 0 (vertices) A precedes B; at f == 1 the A edge precedes B edges
    ones = [i for i, f in enumerate(filt) if abs(f - 1.0) < 1e-12 and dims[i] == 1]
    assert in_a[ones[0]]


UPSTREAM = Path(__file__).resolve().parents[1] / "code" / "tda_stress_gc.py"


@pytest.mark.skipif(not UPSTREAM.exists(), reason="upstream reference script not present")
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_upstream_reference_implementation(seed):
    spec = importlib.util.spec_from_file_location("upstream", UPSTREAM)
    up = importlib.util.module_from_spec(spec)
    sys.modules["upstream"] = up
    spec.loader.exec_module(up)
    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.standard_normal((28, 4)) * 0.3, axis=0)
    b = np.cumsum(rng.standard_normal((28, 4)) * 0.3, axis=0) + 0.2
    mine = mixup_triples(a, b, 2.5)
    theirs = np.asarray(up.mixup_triples(a, b, 2.5, degree=1)).reshape(-1, 3)
    mine = mine[np.lexsort((mine[:, 2], mine[:, 1], mine[:, 0]))]
    theirs = theirs[np.lexsort((theirs[:, 2], theirs[:, 1], theirs[:, 0]))]
    assert mine.shape == theirs.shape and np.allclose(mine, theirs)
