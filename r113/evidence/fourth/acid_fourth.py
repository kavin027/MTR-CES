"""Replay the four geometric fits on frozen ACID supports with authorized private data.

Usage: python -B acid_fourth.py CACHE_DIR OWN_DIR PRIVATE_SCRATCH
The aggregate check in replay.py is independent of this optional computation.
"""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Keep assertions enabled.")
CACHE, OWN, SCRATCH = map(Path, sys.argv[1:])
SCRATCH.mkdir(exist_ok=True, parents=True)
for name in ("TEMP", "TMP", "TMPDIR", "NUMBA_CACHE_DIR"):
    os.environ[name] = str(SCRATCH)
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
SEL = HERE.parent / "selection"
sys.path.insert(0, str(SEL / "acid_pools"))
from readouts import segment, face, guarded

def check(p, expected):
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected, p.name

for file, digest in (
    ("lock/split.npz", "71fcd30cdf93eebb38e30fd21cb3d7ca758b6ddceabdba26262dc5583d3d7b84"),
    ("private/v.npy", "aed1ee244691edf13b74691c245194f99682bf4001d4f44c54f6a861346fb55f"),
    ("private/inner.npy", "70212da344185f9730237e592c7484869a7a4b8480b1d50b3c08537e14f10b03"),
    ("blind/full.npz", "338bb5bfcd484a0676de60cde2c83787abb2f73e8d0cccbb2cb46e16767cb2f1"),
    ("blind/start.npz", "fb67d27df163291f554eb7512ca6db6f7c292656fe69d7b22a08e8f39ca621cc"),
):
    check(CACHE / file, digest)
check(SEL / "acid_pools/readouts.py", "ba3d31de2a8010254c8a9b6a2379d02a9e9491e2d02b91d7f3b722b003f533d3")
expected = {x["setting"]: x["support_sha256"] for x in json.loads(
    (SEL / "acid_shuffle/acid_donors.json").read_text(encoding="utf8"))}

@njit
def registry_dist(X):
    # Preserve the eight-stripe summation in the archived ACID scorer.
    n=len(X); L=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            a=np.zeros(8)
            for p in range(0,X.shape[1],8):
                for h in range(8):a[h]+=X[i,p+h]*X[j,p+h]
            z=0.
            for h in range(8):z+=a[h]
            L[i,j]=L[j,i]=max(0.,2.-2.*z)
    return L

@njit
def weights(d, L, x, q, i, j, k):
    """B and C weights of the joint projection onto triangle ABC."""
    A = L[i, j]
    B = L[i, k]
    C = L[j, k]
    a, t = segment(d[i], d[j], A)
    u, v = t, 0.0
    e, t = segment(d[i], d[k], B)
    if e < a:
        a, u, v = e, 0.0, t
    e, t = segment(d[j], d[k], C)
    if e < a:
        a, u, v = e, 1.0 - t, t
    if guarded(A, B, C):
        m = np.empty((len(q), 2))
        m[:, 0] = x[j] - x[i]
        m[:, 1] = x[k] - x[i]
        b = q - x[i]
        w, _, rank, _ = np.linalg.lstsq(m, b, rcond=len(q) * np.finfo(np.float64).eps)
        if rank == 2 and min(w[0], w[1], 1.0 - w[0] - w[1]) >= 0.0:
            return w[0], w[1]
    else:
        h = (A + B - C) * 0.5
        det = A * B - h * h
        f = (d[i] - d[j] + A) * 0.5
        g = (d[i] - d[k] + B) * 0.5
        s = (f * B - h * g) / det
        t = (g * A - h * f) / det
        if min(s, t, 1.0 - s - t) >= 0.0:
            return s, t
    return u, v


@njit
def fourth(d, L, x, q, i, j, k, T):
    """From the projected point, choose the best segment endpoint. The first exact tie wins."""
    u, v = weights(d, L, x, q, i, j, k)
    p = 1.0 - u - v
    cross = p * u * L[i, j] + p * v * L[i, k] + u * v * L[j, k]
    best = np.inf
    m = -1
    for h in range(len(d)):
        if h == i or h == j or h == k:
            continue
        ell = p * L[i, h] + u * L[j, h] + v * L[k, h] - cross
        z, _ = segment(T, d[h], ell)
        if z < best:
            m = h
            best = z
    return m, best


@njit
def solid(d, L, x, q, i, j, k, l, B4):
    """Return the smaller residual of the boundary and any strict interior fit."""
    a = L[i, j]
    b = L[i, k]
    c = L[i, l]
    e = 0.5 * (a + b - L[j, k])
    f = 0.5 * (a + c - L[j, l])
    g = 0.5 * (b + c - L[k, l])
    h = 0.5 * (d[i] - d[j] + a)
    m = 0.5 * (d[i] - d[k] + b)
    n = 0.5 * (d[i] - d[l] + c)
    A = b * c - g * g
    B = f * g - e * c
    C = e * g - b * f
    D = a * c - f * f
    E = e * f - a * g
    F = a * b - e * e
    det = a * A + e * B + f * C
    # Ill-conditioned Gram solve: use the embedding coordinates instead.
    # On rank loss, all convex combinations already lie on the four triangles.
    if (
        det <= 1.0e-8 * (a + b + c) ** 3
        or min(a, b, c, L[j, k], L[j, l], L[k, l]) <= 1.0e-12
    ):
        M = np.empty((len(q), 3))
        M[:, 0] = x[j] - x[i]
        M[:, 1] = x[k] - x[i]
        M[:, 2] = x[l] - x[i]
        r = q - x[i]
        w, _, rank, _ = np.linalg.lstsq(M, r, rcond=len(q) * np.finfo(np.float64).eps)
        if rank == 3 and min(w[0], w[1], w[2], 1.0 - w.sum()) > 0.0:
            r -= M @ w
            return min(B4, r @ r)
        return B4
    u = (A * h + B * m + C * n) / det
    v = (B * h + D * m + E * n) / det
    w = (C * h + E * m + F * n) / det
    z = 1.0 - u - v - w
    if min(u, v, w, z) > 0.0:
        # Evaluate a feasible convex combination.
        H = (
            z * d[i]
            + u * d[j]
            + v * d[k]
            + w * d[l]
            - z * (u * a + v * b + w * c)
            - u * (v * L[j, k] + w * L[j, l])
            - v * w * L[k, l]
        )
        return min(H, B4)
    return B4


@njit
def readouts(ds, L, X, Q, vertices):
    scores = np.empty((len(Q), 4))
    fourth_indices = np.empty(len(Q), dtype=np.int32)
    for r in range(len(Q)):
        d, q = ds[r], Q[r]
        i, j, k = vertices[r]
        T = min(segment(d[i], d[j], L[i,j])[0], face(d, L, i, j, k, X, q))
        l, line = fourth(d, L, X, q, i, j, k, T)
        assert l >= 0 and l != i and l != j and l != k
        B = min(T, face(d,L,i,j,l,X,q), face(d,L,i,k,l,X,q), face(d,L,j,k,l,X,q))
        H = solid(d, L, X, q, i, j, k, l, B)
        fourth_indices[r] = l
        scores[r,0], scores[r,1], scores[r,2], scores[r,3] = T, B, line, H
    return scores, fourth_indices


def compute(setting, sizes, archive):
    with np.load(OWN / (setting + "-own.npz")) as z:
        supports, own = z["supports"], z["own"]
    assert supports.shape == (175, 3, len(Q), 3)
    assert hashlib.sha256(supports.tobytes()).hexdigest() == expected[setting]
    # Stored selector order is nearest, CES, Frank-Wolfe.
    R = supports[:, 1]
    with np.load(CACHE / "blind" / archive) as z:
        T = z["sc"][:, :, 1]
    pred = np.full((len(Q), 4), -1, dtype=np.int16)
    best = np.full((len(Q), 4), np.inf)
    fourths = np.empty((len(sizes), len(Q)), dtype=np.int32)
    err = 0.
    for c, (a, n) in enumerate(zip(cuts[:-1], sizes, strict=True)):
        assert n >= 4 and R[c].min() >= 0 and R[c].max() < n
        assert (np.diff(np.sort(R[c], axis=1), axis=1) > 0).all()
        X = V[a:a+n]
        scores, fourths[c] = readouts(np.ascontiguousarray(D[:,a:a+n]),
                                      registry_dist(X), X, Q, R[c])
        assert np.isfinite(scores).all() and scores.min() > -1.e-10
        assert (scores[:,3,None] <= scores[:,1:3] + 1.e-10).all()
        assert (scores[:,1:3] <= scores[:,0,None] + 1.e-10).all()
        err = max(err, np.max(np.abs(T[:,c] - scores[:,0])))
        pred[scores < best] = c
        np.minimum(best, scores, out=best)
    assert err < 1.e-10 and pred.min() >= 0
    np.testing.assert_array_equal(pred[:,0], own[1])
    np.testing.assert_array_equal(pred[:,0], T.argmin(1))
    np.savez_compressed(SCRATCH / (setting + "_fourth.npz"), pred=pred, fourth=fourths, best=best)
    print(setting, "max archived triangle error", err, "Line4/H4 differences",
          (pred[:,2] != pred[:,3]).sum(), flush=True)
    return pred


with np.load(CACHE / "lock/split.npz") as z:
    cuts, sizes = z["cuts"], z["start"]
assert np.array_equal(sizes, np.minimum(10, np.diff(cuts))) and sizes.sum() == 1576
V = np.load(CACHE / "private/v.npy", mmap_mode="r")
Q = V[cuts[-1]:]
D = np.load(CACHE / "private/inner.npy", mmap_mode="r")
assert Q.shape == (11042, 768) and D.shape == (11042, 11130)
panels = {"full": compute("full", np.diff(cuts), "full.npz"),
          "cap10": compute("cap10", sizes, "start.npz")}
# Reference labels are accessed only after both label matrices have been saved.
check(CACHE / "private/gold.npy", "bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5")
gold = np.load(CACHE / "private/gold.npy")
assert len(np.unique(gold)) == 175
with (SCRATCH / "acid_counts.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["task","budget","label","MTR-CES","B4","Line4","H4","n","n_Line4_H4_differ"])
    for setting, pred in panels.items():
        flags = pred == gold[:,None]
        groups = np.column_stack((gold, flags))
        different = Counter(map(tuple, groups[pred[:,2] != pred[:,3]]))
        distinct, counts = np.unique(groups, axis=0, return_counts=True)
        for key, count in zip(distinct, counts, strict=True):
            w.writerow(["ACID", setting, *key, count, different[tuple(key)]])
        print(setting, "correct", flags.sum(0))

with (HERE / "counts.csv").open(encoding="utf8", newline="") as f:
    published = [r for r in csv.DictReader(f) if r["task"] == "ACID"]
with (SCRATCH / "acid_counts.csv").open(encoding="utf8", newline="") as f:
    assert list(csv.DictReader(f)) == published
print("PASS both ACID panels match the published grouped counts.")
