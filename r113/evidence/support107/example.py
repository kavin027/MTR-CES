"""Check the strict example using rational arithmetic and rigorous square-root bounds."""
from fractions import Fraction as F
from math import isqrt


def vector(*components, denom=1):
    return tuple(F(n, denom) for n in components)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y))


def step(x, t, d):
    return tuple(a+t*b for a, b in zip(x, d))


def cost(q, x):
    d = sub(q, x)
    return dot(d, d)


def segment(q, x, z):
    d = sub(z, x)
    t = max(F(0), min(F(1), dot(sub(q, x), d)/dot(d, d)))
    p = step(x, t, d)
    return cost(q, p), p


def triangle(q, a, x, z):
    # Every triangle in this example has an interior plane projection.
    d, f, r = sub(x, a), sub(z, a), sub(q, a)
    A, B, C = dot(d, d), dot(d, f), dot(f, f)
    D, E = dot(r, d), dot(r, f)
    det = A*C-B*B
    assert det > 0
    s, t = (C*D-B*E)/det, (A*E-B*D)/det
    weights = (1-s-t, s, t)
    assert min(weights) > 0
    p = step(step(a, s, d), t, f)
    assert dot(sub(q, p), d) == dot(sub(q, p), f) == 0
    return cost(q, p), weights, p


def sqrt_bounds(x):
    scale = 10**30
    k = isqrt(x.numerator * scale**2 // x.denominator)
    lo, hi = F(k, scale), F(k+1, scale)
    assert lo**2 <= x < hi**2
    return lo, hi


def verify():
    q = vector(0, 0, 1)
    a = vector(6, 2, 3, denom=7)
    b = vector(-6, -2, -3, denom=7)
    u = vector(-6, 3, -2, denom=7)
    v = vector(3, -6, 2, denom=7)
    w = vector(4, 0, 3, denom=5)
    assert all(dot(x, x) == 1 for x in (q, a, b, u, v, w))
    assert cost(q, a) < min(cost(q, x) for x in (b, u, v))
    T = cost(q, w)
    assert T == F(4, 5)
    (B, y), (Bu, _), (Bv, _) = [segment(q, a, x) for x in (b, u, v)]
    assert B == F(40, 49) < Bu == F(702, 833) < Bv == F(1622, 1813)
    assert y == vector(18, 6, 9, denom=49)
    A, alpha, z = triangle(q, a, u, v)
    I, _, _ = triangle(q, a, b, u)
    R, _, _ = triangle(q, a, b, v)
    assert A == F(404496, 563059) < R == F(1764, 2257) < T < I == F(180, 221)
    assert alpha == vector(5331, 2710, 3450, denom=11491)
    G, E = B-A, cost(z, y)
    mean_num = (G+E)/2
    assert mean_num == dot(sub(q, y), sub(z, y)) == F(241000, 3941413)
    L = [cost(x, y) for x in (u, v)]
    assert L == [F(622, 343), F(334, 343)]
    bounds = [sqrt_bounds(ell) for ell in L]
    Wlo, Whi = (sum(w*x[j] for w, x in zip(alpha[1:], bounds)) for j in (0, 1))
    gamma_lo, gamma_hi = (mean_num/Whi)**2, (mean_num/Wlo)**2
    du, dv = (B-segment(q, y, x)[0] for x in (u, v))
    rho = B-T
    assert du == F(50, 106673) < gamma_lo <= gamma_hi < rho == F(4, 245) < dv == F(1922, 57281)
    assert gamma_hi-gamma_lo < F(1, 10**28)
    assert dv <= B-R <= G
    print("Strict example passed. delta_I =", du, "Gamma ~", format(float(gamma_lo), ".12g"),
          "rho =", rho, "support = delta_R =", dv)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    verify()

