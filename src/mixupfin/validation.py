"""Independent brute-force checks of the mixup barcode.

`image_persistence_bruteforce` computes the degree-k image persistence barcode
of VR(A) -> VR(A u B) from the rank invariant with explicit GF(2) linear
algebra, with no matrix reduction and no matching.  It is slow and only usable
for small clouds, which is exactly what makes it a trustworthy oracle for the
fast implementation in `mixup.py`.
"""
from __future__ import annotations

import numpy as np

from .mixup import union_filtration


def gf2_rref(M: np.ndarray):
    """Reduced row echelon form over GF(2).  Returns (R, pivot_cols)."""
    R = (np.asarray(M) % 2).astype(np.uint8).copy()
    rows, cols = R.shape
    pivots, r = [], 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.flatnonzero(R[r:, c])
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            R[[r, p]] = R[[p, r]]
        mask = R[:, c].astype(bool)
        mask[r] = False
        R[mask] ^= R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def gf2_rank(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    return len(gf2_rref(M)[1])


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Basis of {x : M x = 0} over GF(2), as columns of an (ncols x dim) array."""
    rows, cols = M.shape
    if rows == 0:
        return np.eye(cols, dtype=np.uint8)
    R, piv = gf2_rref(M)
    free = [c for c in range(cols) if c not in piv]
    basis = np.zeros((cols, len(free)), dtype=np.uint8)
    for j, f in enumerate(free):
        basis[f, j] = 1
        for i, pc in enumerate(piv):
            if R[i, f]:
                basis[pc, j] = 1
    return basis


def image_persistence_bruteforce(cloud_a: np.ndarray, cloud_b: np.ndarray,
                                 max_edge_length: float, degree: int = 1) -> np.ndarray:
    """Degree-`degree` image barcode of H(VR(A)) -> H(VR(A u B)) as an (m, 2)
    array of (birth, death) with multiplicity; deaths beyond the cap are
    reported as max_edge_length.  Zero-length bars are omitted."""
    simplices, filt, dims, in_a = union_filtration(cloud_a, cloud_b, max_edge_length, degree + 1)
    k = degree
    idx_k = np.flatnonzero(dims == k)                   # k-simplices (rows of d_{k+1})
    idx_km1 = np.flatnonzero(dims == k - 1)
    idx_kp1 = np.flatnonzero(dims == k + 1)
    pos_k = {int(s): i for i, s in enumerate(idx_k)}
    pos_km1 = {int(s): i for i, s in enumerate(idx_km1)}
    index = {s: i for i, s in enumerate(simplices)}

    def faces(j):
        s = simplices[j]
        return [index[s[:i] + s[i + 1:]] for i in range(len(s))]

    # boundary matrices over the full complex
    d_k = np.zeros((len(idx_km1), len(idx_k)), dtype=np.uint8)
    for col, j in enumerate(idx_k):
        for f in faces(j):
            d_k[pos_km1[f], col] ^= 1
    d_kp1 = np.zeros((len(idx_k), len(idx_kp1)), dtype=np.uint8)
    for col, j in enumerate(idx_kp1):
        for f in faces(j):
            d_kp1[pos_k[f], col] ^= 1

    # event levels: births (A k-simplices) and deaths ((k+1)-simplices)
    levels = np.unique(np.concatenate([filt[idx_k][in_a[idx_k]], filt[idx_kp1]]))
    levels = levels[levels <= max_edge_length]
    m = len(levels)

    def rank_image(i: int, j: int) -> int:
        vi, vj = levels[i], levels[j]
        colsL = [c for c, s in enumerate(idx_k) if in_a[s] and filt[s] <= vi]
        if not colsL:
            return 0
        rowsL = [r for r, s in enumerate(idx_km1) if in_a[s] and filt[s] <= vi]
        Z = gf2_nullspace(d_k[np.ix_(rowsL, colsL)]) if rowsL else np.eye(len(colsL), dtype=np.uint8)
        if Z.shape[1] == 0:
            return 0
        rowsK = [r for r, s in enumerate(idx_k) if filt[s] <= vj]
        colsB = [c for c, s in enumerate(idx_kp1) if filt[s] <= vj]
        Zfull = np.zeros((len(rowsK), Z.shape[1]), dtype=np.uint8)
        rowK_pos = {r: i for i, r in enumerate(rowsK)}
        for jj, c in enumerate(colsL):
            Zfull[rowK_pos[c]] ^= Z[jj]
        B = d_kp1[np.ix_(rowsK, colsB)] if colsB else np.zeros((len(rowsK), 0), dtype=np.uint8)
        dimZ, dimB = Z.shape[1], gf2_rank(B)
        dim_sum = gf2_rank(np.hstack([Zfull, B]))
        return dimZ - (dimZ + dimB - dim_sum)

    r = np.zeros((m, m), dtype=int)
    for i in range(m):
        for j in range(i, m):
            r[i, j] = rank_image(i, j)

    def R(i, j):
        return 0 if i < 0 else r[i, j]

    bars = []
    for i in range(m):
        for j in range(i + 1, m):
            mult = R(i, j - 1) - R(i - 1, j - 1) - R(i, j) + R(i - 1, j)
            bars.extend([(levels[i], levels[j])] * mult)
        mult_inf = R(i, m - 1) - R(i - 1, m - 1)
        bars.extend([(levels[i], float(max_edge_length))] * mult_inf)
    out = np.asarray(bars, dtype=float).reshape(-1, 2)
    out = out[out[:, 1] > out[:, 0]]
    return out[np.lexsort((out[:, 1], out[:, 0]))]
