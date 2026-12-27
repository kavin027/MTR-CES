"""Independent coordinate check of the ACID outputs, for holders of private inputs only.

Usage: python -B check_acid.py CACHE_DIR OWN_DIR PRIVATE_SCRATCH
Use the same directories as for acid_fourth.py.
"""
from itertools import combinations
import os
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Keep assertions enabled.")
cache, own, scratch = map(Path, sys.argv[1:])
for key in ("TMP", "TEMP", "TMPDIR"):
    os.environ[key] = str(scratch)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def project(q, X):
    # Solve least squares for each possible active subset of the four vertices.
    # Reject affine projections outside the subset and keep its faces separately.
    triangle = boundary = hull = np.inf
    for size in range(1, 5):
        for subset in combinations(range(4), size):
            a = X[subset[0]]
            if size == 1:
                point = a
            else:
                M = (X[list(subset[1:])] - a).T
                w, _, rank, _ = np.linalg.lstsq(M, q-a, rcond=None)
                if rank < size-1 or min(w) < 0. or w.sum() > 1.:
                    continue
                point = a + M @ w
            value = (point-q) @ (point-q)
            if 3 not in subset and value < triangle:
                triangle, r = value, point
            if size <= 3:
                boundary = min(boundary, value)
            hull = min(hull, value)
    return triangle, r, boundary, hull


def verify(q, X, vertices, chosen):
    tri, r, boundary, hull = project(q, X[[*vertices, chosen]])
    # A tied minimum is acceptable here because the coordinate sums can round differently.
    U = X - r
    length = (U*U).sum(axis=1)
    t = np.divide(U @ (q-r), length, out=np.zeros_like(length), where=length > 0.)
    residual = (q-r) - U * np.clip(t, 0., 1.)[:,None]
    values = (residual * residual).sum(axis=1)
    values[vertices] = np.inf
    assert values[chosen] <= values.min() + 1.e-10
    return np.array([tri, boundary, values[chosen], hull])


with np.load(cache / "lock/split.npz") as z:
    cuts, cap = z["cuts"], z["start"]
V = np.load(cache / "private/v.npy", mmap_mode="r")
Q = V[cuts[-1]:]
for setting, sizes in (("full", np.diff(cuts)), ("cap10", cap)):
    with np.load(own / (setting + "-own.npz")) as z:
        R = z["supports"][:,1]
    with np.load(scratch / (setting + "_fourth.npz")) as z:
        pred, fourth, best = z["pred"], z["fourth"], z["best"]
    # Include every winning intent for any decision with conflicting predictions,
    # then sample additional decisions deterministically across the query sequence.
    changed = np.flatnonzero(np.any(pred != pred[:,0,None], axis=1))
    sample = np.union1d(changed, np.linspace(0, len(Q)-1, 128, dtype=int))
    error = 0.
    cells = 0
    for i in sample:
        for c in np.unique(pred[i]):
            X = V[cuts[c]:cuts[c]+sizes[c]]
            result = verify(Q[i], X, R[c,i], fourth[c,i])
            wins = pred[i] == c
            assert np.all(result >= best[i] - 1.e-10)
            error = max(error, np.max(np.abs(result[wins] - best[i,wins])))
            cells += 1
    assert error < 1.e-10
    print(setting, "changed decisions", len(changed), "checked winners", cells, "max error", error)
