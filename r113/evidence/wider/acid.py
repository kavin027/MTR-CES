"""Recheck labels on frozen ACID matrices. Run with CACHE OWN PRIVATE_SCRATCH."""

import sys
import hashlib
import json
from pathlib import Path
import numpy as np
from numba import njit

assert __debug__
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection/acid_pools"))
from readouts import face, segment


def check_inputs(A, O):
    pins = {
        "lock/split.npz": "71fcd30cdf93eebb38e30fd21cb3d7ca758b6ddceabdba26262dc5583d3d7b84",
        "private/v.npy": "aed1ee244691edf13b74691c245194f99682bf4001d4f44c54f6a861346fb55f",
        "private/inner.npy": "70212da344185f9730237e592c7484869a7a4b8480b1d50b3c08537e14f10b03",
        "blind/start.npz": "fb67d27df163291f554eb7512ca6db6f7c292656fe69d7b22a08e8f39ca621cc",
        "blind/full.npz": "338bb5bfcd484a0676de60cde2c83787abb2f73e8d0cccbb2cb46e16767cb2f1",
    }
    for name, h in pins.items():
        with (A / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h, name
    sel = HERE.parent / "selection"
    with (sel / "acid_pools/readouts.py").open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "ba3d31de2a8010254c8a9b6a2379d02a9e9491e2d02b91d7f3b722b003f533d3"
        )
    pins = json.loads((sel / "acid_shuffle/acid_donors.json").read_text(encoding="utf-8"))
    for entry in pins:
        with np.load(O / (entry["setting"] + "-own.npz")) as z:
            assert hashlib.sha256(z["supports"].tobytes()).hexdigest() == entry["support_sha256"]


@njit
def lengths(x):
    L = np.zeros((len(x), len(x)))
    for j in range(len(x)):
        for i in range(j):
            acc = np.zeros(8)
            for p in range(0, x.shape[1], 8):
                for h in range(8):
                    acc[h] += x[i, p + h] * x[j, p + h]
            total = 0.0
            for h in range(8):
                total += acc[h]
            L[i, j] = L[j, i] = max(0.0, 2.0 - 2.0 * total)
    return L


@njit
def screen(ds, L, ub):
    # For any y and any convex combination z of this intent's vertices,
    # ||q-z||^2 >= min_i (||q-x_i||^2 - ||y-x_i||^2).
    # Improve the test direction by moving y along a segment, never
    # substituting the resulting fit for the minimum over all triangles.
    keep = np.ones(len(ds), np.bool_)
    lb = np.empty(len(ds))
    for r in range(len(ds)):
        d = ds[r]
        i = d.argmin()
        ell = L[i].copy()
        s = d[i]
        lb[r] = -np.inf
        for it in range(48):
            m = np.inf
            j = -1
            for k in range(len(d)):
                a = d[k] - ell[k]
                if a < m:
                    m = a
                    j = k
            lb[r] = max(m, lb[r])
            if m > ub[r] + 1.0e-8:
                keep[r] = False
                break
            if s <= ub[r] + 1.0e-8 or ell[j] <= 1.0e-12:
                break
            l = ell[j]
            s, t = segment(s, d[j], l)
            for k in range(len(ell)):
                ell[k] = (1 - t) * ell[k] + t * L[j, k] - t * (1 - t) * l
    return keep, lb


@njit
def complete(x, q, ds, L, w):
    out = np.empty((len(q), 2))
    for r in range(len(q)):
        d = ds[r]
        i, j, k = w[r]
        out[r, 0] = face(d, L, i, j, k, x, q[r])
        best = np.inf
        for m in range(len(x)):
            if m != i and m != j:
                best = min(best, face(d, L, i, j, m, x, q[r]))
        out[r, 1] = best
    return out


@njit
def exhaustive(x, q, ds, L, idx):
    out = np.full((len(idx), 2), np.inf)
    for h in range(len(idx)):
        r = idx[h]
        d = ds[r]
        a = d.argmin()
        best = anchored = np.inf
        for i in range(len(x) - 2):
            for j in range(i + 1, len(x) - 1):
                for k in range(j + 1, len(x)):
                    value = face(d, L, i, j, k, x, q[r])
                    if i == a or j == a or k == a:
                        anchored = min(anchored, value)
                    best = min(best, value)
        out[h, 0] = anchored
        out[h, 1] = best
    return out


def prepare(A, O, tmp, setting):
    with np.load(A / "lock/split.npz") as z:
        cuts = z["cuts"]
        ns = np.diff(cuts) if setting == "full" else z["start"]
    f = "full" if setting == "full" else "start"
    with np.load(A / "blind" / (f + ".npz")) as z:
        sc = z["sc"]
    with np.load(O / (setting + "-own.npz")) as z:
        w = z["supports"][:, 1].copy()
        assert np.array_equal(z["own"][1], sc[:, :, 1].argmin(1))
    v = np.load(A / "private/v.npy", mmap_mode="r")
    q = v[cuts[-1] :]
    ds = np.load(A / "private/inner.npy", mmap_mode="r")
    ub = sc[:, :, 0].min(1)
    LB = np.empty_like(sc[:, :, 0])
    keep = np.empty(LB.shape, dtype=bool)
    C = np.empty_like(LB)
    err = 0.0
    for c, (l, n) in enumerate(zip(cuts, ns)):
        x = v[l : l + n]
        L = lengths(x)
        d = np.ascontiguousarray(ds[:, l : l + n])
        assert np.array_equal(d.argmin(1), w[c, :, 0])
        keep[:, c], LB[:, c] = screen(d, L, ub)
        vals = complete(x, q, d, L, w[c])
        err = max(err, np.max(np.abs(vals[:, 0] - sc[:, c, 1])))
        C[:, c] = vals[:, 1]
    assert (
        err < 1.0e-10
        and (LB - sc[:, :, 0]).max() < 1.0e-10
        and (sc[:, :, 0] - C).max() < 1.0e-10
        and (C - sc[:, :, 1]).max() < 1.0e-10
    )
    assert keep[np.arange(len(q)), sc[:, :, 0].argmin(1)].all()
    mask = keep & (keep.sum(1) > 1)[:, None]
    triangles = ns * (ns - 1) * (ns - 2) // 6
    print(
        setting,
        "cells, contenders, contested decisions, contested cells, triangles, total candidates, CES error",
        keep.size,
        keep.sum(),
        (keep.sum(1) > 1).sum(),
        mask.sum(),
        mask.sum(0) @ triangles,
        len(q) * sum(triangles),
        err,
        flush=True,
    )
    np.savez(tmp / (setting + "-screen.npz"), keep=keep, LB=LB, C=C)


def labels(A, tmp, setting):
    with np.load(A / "lock/split.npz") as z:
        cuts = z["cuts"]
        ns = np.diff(cuts) if setting == "full" else z["start"]
    f = "full" if setting == "full" else "start"
    with np.load(A / "blind" / (f + ".npz")) as z:
        sc = z["sc"]
    v = np.load(A / "private/v.npy", mmap_mode="r")
    q = v[cuts[-1] :]
    ds = np.load(A / "private/inner.npy", mmap_mode="r")
    with np.load(tmp / (setting + "-screen.npz")) as z:
        keep = z["keep"]
        LB = z["LB"]
        C = z["C"]
    many = keep.sum(1) > 1
    mask = keep & many[:, None]
    checks = mask.copy()
    if setting == "cap10":
        checks[:] = True
    else:
        checks[0, :] = True
    E = np.full(C.shape, np.inf)
    err = 0.0
    for c, (l, n) in enumerate(zip(cuts, ns)):
        x = v[l : l + n]
        idx = np.flatnonzero(checks[:, c])
        d = np.ascontiguousarray(ds[:, l : l + n])
        vals = exhaustive(x, q, d, lengths(x), idx)
        err = max(err, np.max(np.abs(vals[:, 0] - sc[idx, c, 0])))
        E[idx, c] = vals[:, 1]
        if c % 50 == 0:
            print(setting, c, idx.size, err, flush=True)
    assert (LB - E).max() < 1.0e-10 and err < 1.0e-10
    exact = sc[:, :, 0].argmin(1)
    exact[many] = np.where(mask, E, np.inf).argmin(1)[many]
    all_checked = np.all(checks, axis=1)
    assert np.array_equal(exact[all_checked], E[all_checked].argmin(1))
    pred = np.stack((sc[:, :, 1].argmin(1), C.argmin(1), sc[:, :, 0].argmin(1), exact), 1)
    tri = ns * (ns - 1) * (ns - 2) // 6
    summary = np.array(
        [
            keep.size,
            keep.sum(),
            many.sum(),
            mask.sum(),
            mask.sum(0) @ tri,
            len(q) * sum(tri),
            checks.sum(),
            checks.sum(0) @ tri,
            (checks & ~keep).sum(),
        ]
    )
    print(
        setting,
        summary,
        "A error",
        err,
        "differences vs CES",
        np.sum(pred != pred[:, :1], 0),
        flush=True,
    )
    np.savez(tmp / (setting + "-labels.npz"), pred=pred, summary=summary, err=err, E=E)


if __name__ == "__main__":
    A, O, tmp = map(Path, sys.argv[1:])
    tmp.mkdir(parents=True, exist_ok=True)
    check_inputs(A, O)
    for setting in ("cap10", "full"):
        prepare(A, O, tmp, setting)
        labels(A, tmp, setting)
