"""Mixup barcode of Wagner, Arustamyan, Wheeler & Bubenik (2024) via image persistence.

Given a reference cloud A and a current cloud B, every bar (b, d) of VR(A) in
degree k is paired with the time d' <= d at which the same class becomes a
boundary in the union filtration VR(A u B).  The triple (b, d', d) is the mixup
barcode; the mixup percentage MP_k averages the fractional lifetime lost,
(d - d') / (d - b), over bars of positive length.

Implementation: the canonical matching of image persistence (Cohen-Steiner,
Edelsbrunner, Harer & Morozov 2009).  Build the union filtration once, order
rows so that A-simplices precede B-simplices, and reduce the boundary matrix
of VR(A) embedded in the union (B_L) and the union's own boundary matrix (B_K)
over Z_2.  The pivot of a killing column of the reduced B_K then points at the
A-simplex whose class it destroys, with no tolerance or matching heuristic.

Columns are Python integers used as bitsets, which makes the XOR reduction
fast enough to run for every trading day of a decade-long sample.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist


def union_filtration(cloud_a: np.ndarray, cloud_b: np.ndarray,
                     max_edge_length: float, max_dim: int):
    """Simplices of VR(A u B) with diameter <= max_edge_length, up to max_dim.

    Ordered by filtration value; at ties A-simplices precede B-simplices,
    lower dimensions precede higher ones, then lexicographic vertex order.
    Returns (simplices, filt, dims, in_a).
    """
    cloud_a = np.asarray(cloud_a, dtype=float)
    cloud_b = np.asarray(cloud_b, dtype=float)
    n_a = len(cloud_a)
    union = np.vstack([cloud_a, cloud_b])
    n = len(union)
    D = cdist(union, union)

    parts = [(np.zeros(n), 0, np.arange(n)[:, None])]
    if max_dim >= 1:
        iu, ju = np.triu_indices(n, 1)
        f = D[iu, ju]
        keep = f <= max_edge_length
        parts.append((f[keep], 1, np.column_stack([iu[keep], ju[keep]])))
    for dim in range(2, max_dim + 1):
        combos = np.fromiter((v for c in combinations(range(n), dim + 1) for v in c),
                             dtype=np.int64).reshape(-1, dim + 1)
        f = np.zeros(len(combos))
        for u, v in combinations(range(dim + 1), 2):
            f = np.maximum(f, D[combos[:, u], combos[:, v]])
        keep = f <= max_edge_length
        parts.append((f[keep], dim, combos[keep]))

    f_all = np.concatenate([p[0] for p in parts])
    dim_all = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
    grp_all = np.concatenate([(p[2].max(axis=1) >= n_a).astype(int) for p in parts])
    lex_all = np.concatenate([np.arange(len(p[0])) for p in parts])
    order = np.lexsort((lex_all, dim_all, grp_all, f_all))

    gen = []
    for p in parts:
        gen.extend(map(tuple, p[2].tolist()))
    simplices = [gen[i] for i in order]
    return simplices, f_all[order], dim_all[order], grp_all[order] == 0


def _boundary_bitsets(simplices, in_a, row_pos):
    index = {s: i for i, s in enumerate(simplices)}
    n = len(simplices)
    cols_k = [0] * n
    cols_l = [0] * n
    for j, s in enumerate(simplices):
        if len(s) == 1:
            continue
        c = 0
        for k in range(len(s)):
            c |= 1 << int(row_pos[index[s[:k] + s[k + 1:]]])
        cols_k[j] = c
        if in_a[j]:
            cols_l[j] = c
    return cols_k, cols_l


def reduce_z2(cols: list[int]):
    """Standard persistence reduction on bitset columns; pivot = highest set bit."""
    cols = list(cols)
    pivots: dict[int, int] = {}
    for j in range(len(cols)):
        c = cols[j]
        while c:
            p = c.bit_length() - 1
            q = pivots.get(p)
            if q is None:
                pivots[p] = j
                break
            c ^= cols[q]
        cols[j] = c
    return cols, pivots


def mixup_triples(cloud_a: np.ndarray, cloud_b: np.ndarray,
                  max_edge_length: float = 2.5, degree: int = 1) -> np.ndarray:
    """Mixup barcode of A -> A u B in the given degree as an (m, 3) array of
    (birth, d_prime, death) with birth <= d_prime <= death.  Deaths beyond the
    filtration cap are reported as max_edge_length."""
    simplices, filt, dims, in_a = union_filtration(
        cloud_a, cloud_b, max_edge_length, max_dim=degree + 1)
    n = len(simplices)
    inf = float(max_edge_length)

    a_rows = np.flatnonzero(in_a)
    b_rows = np.flatnonzero(~in_a)
    perm = np.concatenate([a_rows, b_rows])
    row_pos = np.empty(n, dtype=np.int64)
    row_pos[perm] = np.arange(n)

    cols_k, cols_l = _boundary_bitsets(simplices, in_a, row_pos)
    red_l, piv_l = reduce_z2(cols_l)
    _, piv_k = reduce_z2(cols_k)
    death_col_l = {int(perm[p]): c for p, c in piv_l.items()}
    death_col_k = {int(perm[p]): c for p, c in piv_k.items()}

    out = []
    for j in np.flatnonzero((dims == degree) & in_a):
        j = int(j)
        if red_l[j]:
            continue                       # negative simplex in L: not a birth
        birth = float(filt[j])
        cl = death_col_l.get(j)
        death = float(filt[cl]) if cl is not None else inf
        ck = death_col_k.get(j)
        d_prime = float(filt[ck]) if ck is not None else inf
        out.append((birth, min(max(d_prime, birth), death), death))
    return np.asarray(out, dtype=float).reshape(-1, 3)


def mixup_percentage(triples: np.ndarray, eps0: float = 1e-10) -> float:
    """MP_k = mean over bars with d - b > eps0 of (d - d') / (d - b), in [0, 1]."""
    t = np.asarray(triples, dtype=float).reshape(-1, 3)
    if t.size == 0:
        return 0.0
    length = t[:, 2] - t[:, 0]
    keep = length > eps0
    if not keep.any():
        return 0.0
    pct = (t[keep, 2] - t[keep, 1]) / length[keep]
    return float(np.clip(pct.mean(), 0.0, 1.0))


def mixup_barcode_distance(cloud_a: np.ndarray, cloud_b: np.ndarray,
                           max_edge_length: float = 2.5, eps0: float = 1e-10,
                           degree: int = 1) -> float:
    """MP_degree(A, B): one call for the stress pipeline."""
    return mixup_percentage(mixup_triples(cloud_a, cloud_b, max_edge_length, degree), eps0)
