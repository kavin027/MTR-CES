"""Recompute the two offline criteria and selected fits from anonymous scalar geometry."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parent
TOL = 1e-10
CATALOGS = "BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID".split()
GEOMETRY = ("D_edge D_rival t edge_sq alpha_a alpha_b alpha_1 alpha_2 "
            "L1 h1 c1 L2 h2 c2 cross12 LI hI LR hR cR").split()
WITNESS = "rho G E L_out delta_I delta_R joint_gain".split()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def close(x, y):
    assert abs(x-y) <= TOL, (x, y)


def line_gain(h, L):
    """Maximum of 2*s*h-s*s*L for s in [0,1]."""
    assert L > 0.
    s = min(1., max(0., h/L))
    return s*(2*h-s*L)


def segment(h, L):
    assert h <= .5*L + TOL
    value = line_gain(h, L)
    close(value, max(0., h)**2/L)
    return value


def triangle(t, U, L, h, c):
    """Refit on the selected triangle with coordinates along e and d_R about y."""
    # a and b are -t*e and (1-t)*e. The first edge has gain zero.
    best = 0.
    for k in (-t, 1-t):
        # From k*e to d_R, the residual is r-k*e and the direction is d_R-k*e.
        ell = L-2*k*c+k*k*U
        best = max(best, line_gain(h-k*c+k*k*U, ell)-k*k*U)
    m = L-c*c/U
    assert m > 0.
    v = h/m
    w = -v*c/U
    if 0 <= v <= 1 and -t*(1-v) <= w <= (1-t)*(1-v):
        best = max(best, v*h)
    return best


def recover(row, old):
    for name in ("setting", "catalog", "pattern", "third_in_outside"):
        assert row[name] == old[name]
    bits = row["pattern"]
    assert len(bits) == 13 and set(bits) <= {"0","1"}
    active, scalar, allpts, cert, indep, seq, joint, completion, kept, tight, ok, same, r_ok = map(int, bits)
    picked = int(row["third_in_outside"])
    assert active and picked in (0,1) and (not same or ok == r_ok)
    data = [float(row[k]) for k in GEOMETRY]
    assert all(map(math.isfinite, data))
    B, T, t, U, wa, wb, w1, w2, L1, h1, c1, L2, h2, c2, c12, LI, hI, LR, hR, cR = data
    rho = B-T
    assert 0 <= T < B <= 4+TOL and rho > TOL
    assert TOL < t <= .5+TOL and U > 0
    close(wa+wb+w1+w2, 1.)
    assert wa > TOL and w1 > TOL and L1 > 0
    assert int(old["b_positive"]) == kept == (wb > TOL)
    assert int(old["outside"]) == 2-kept
    if kept:
        assert w2 == L2 == h2 == c2 == c12 == 0.
    else:
        assert wb == 0. and w2 > TOL and L2 > 0.
    if picked:
        assert (LR,hR,cR) in ((L1,h1,c1), (L2,h2,c2))

    # Compute E and G from z_A-y = k*e + w1*d1 + w2*d2, with r perpendicular to e.
    k = (1-t)*wb-t*wa
    ze = k*U+w1*c1+w2*c2
    z1 = k*c1+w1*L1+w2*c12
    z2 = k*c2+w1*c12+w2*L2
    E = k*ze+w1*z1+w2*z2
    G = 2*(w1*h1+w2*h2)-E
    assert E >= 0 and rho+TOL < G <= B+TOL
    # Every recovered A optimum is interior on its three-point support.
    close(h1-z1-t*ze, 0.)
    close(ze if kept else h2-z2-t*ze, 0.)
    p1, p2 = w1*math.sqrt(L1), w2*math.sqrt(L2)
    W = p1+p2
    assert W > TOL and p1 >= p2
    gamma = ((G+E)/(2*W))**2
    assert gamma <= G+TOL
    gamma = min(G, gamma)
    all_gain = min(G, ((G+E)/(2*(W+(t*wa+(1-t)*wb)*math.sqrt(U))))**2)

    s1, s2 = h1/math.sqrt(L1), (h2/math.sqrt(L2) if not kept else 0.)
    avg = (p1*s1+p2*s2)/W
    assert avg > 0.
    close(avg, math.sqrt(gamma))
    supp = max(0., s1, s2)**2
    close(supp, max(segment(h1,L1), 0. if kept else segment(h2,L2)))
    dI = segment(hI, LI)
    dR = segment(hR, LR)
    dJ = triangle(t,U,LR,hR,cR)
    for col, value in zip(WITNESS, (rho,G,E,W,dI,dR,dJ)):
        close(value, float(old[col]))
    assert gamma <= supp+TOL and max(supp,dI) <= dR+TOL
    assert dR <= dJ+TOL and dJ <= G+TOL
    if kept:
        close(supp, gamma)
    # Empirical checks of these particular panels.
    assert (supp > gamma+TOL) == (not kept)
    assert (abs(dR-gamma) <= TOL) == tight
    assert (abs(dR-supp) <= TOL) == picked

    passes = lambda gain: gain > rho+TOL
    values = (gamma, supp, dI, dR, dJ)
    near = any(abs(g-rho) <= TOL for g in values)
    assert not near
    assert [int(passes(g)) for g in (G*G/16,all_gain,gamma,dI,dR,dJ)] == [
        scalar, allpts, cert, indep, seq, joint]
    strength = passes(supp)
    assert cert <= strength <= seq <= joint <= completion and indep <= seq
    assert not joint or same
    extra = strength and not cert
    # No dI falls in the tolerance band. The weak and guarded comparisons agree.
    fails = dI <= rho
    assert fails == (not indep)
    return kept, wa, dict(
        n=1, anchor_positive=wa > TOL, gamma=cert, support=strength, sequential=seq,
        joint=joint, independent=indep, conditional_only=seq and fails,
        gamma_no_ind=cert and fails, support_no_ind=strength and fails,
        extra_no_ind=extra and fails, extra_no_ind_correct=extra and fails and ok,
        extra_no_ind_wrong=extra and fails and not ok,
        gamma_correct=cert and ok, support_correct=strength and ok,
        extra=extra, extra_correct=extra and ok, extra_wrong=extra and not ok,
        seq_no_support=seq and not strength, joint_no_seq=joint and not seq,
        support_gt_gamma=supp > gamma+TOL, gamma_eq_seq=tight, support_eq_seq=picked,
        near_rho=near)


def reconstruct():
    grouped = defaultdict(list)
    observed = Counter()
    original = read(ROOT.parent/"witness106/open.csv")
    for j, (row, old) in enumerate(zip_longest(read(ROOT/"directions.csv"), original), 2):
        assert row and old
        try:
            rec = recover(row, old)
        except AssertionError as err:
            raise AssertionError(f"directions.csv line {j} failed") from err
        s, c = row["setting"], row["catalog"]
        observed[s,c,row["pattern"]] += 1
        grouped[s,c].append(rec)
    expected = Counter()
    for row in read(ROOT.parent/"decision/events.csv"):
        if row["pattern"][0] == "1":
            expected[row["setting"], row["catalog"], row["pattern"]] += int(row["count"])
    assert observed == expected
    assert set(grouped) == {(s, c) for c in CATALOGS for s in ("full", "cap10")}
    return grouped


def summarize(setting, catalog, records):
    for stratum, flag in (("all",None), ("keep",1), ("omit",0)):
        subset = [(wa, v) for k, wa, v in records if flag is None or k == flag]
        counts = {key: sum(v[key] for _, v in subset) for key in subset[0][1]}
        assert counts["support"]-counts["gamma"] == counts["extra"]
        assert counts["extra_correct"]+counts["extra_wrong"] == counts["extra"]
        assert counts["support_no_ind"]-counts["gamma_no_ind"] == counts["extra_no_ind"]
        assert counts["extra_no_ind_correct"]+counts["extra_no_ind_wrong"] == counts["extra_no_ind"]
        assert counts["conditional_only"] == counts["sequential"]-counts["independent"]
        yield dict(setting=setting, catalog=catalog, stratum=stratum, **counts,
                   min_alpha_a=min(wa for wa, _ in subset))


def table(filename, rows, write):
    path = ROOT/filename
    if write:
        with path.open("w", encoding="ascii", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    assert list(read(path)) == [{k: str(v) for k,v in row.items()} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate both count tables")
    args = parser.parse_args()
    run_path(str(ROOT/"example.py"))["verify"]()
    groups = reconstruct()
    per_catalog, totals = [], []
    for s, n in (("full",4253), ("cap10",5747)):
        block = []
        for c in CATALOGS:
            subset = groups[s,c]
            per_catalog.extend(summarize(s,c,subset))
            block.extend(subset)
        assert len(block) == n
        totals.extend(summarize(s,"pooled",block))
    table("by_catalog.csv", per_catalog, args.write)
    table("pooled.csv", totals, args.write)
    for row in totals:
        print(row["setting"], row["stratum"], "n", row["n"], "Gamma", row["gamma"],
              "support", row["support"], "sequential", row["sequential"], "joint", row["joint"],
              "extra correct", row["extra_correct"], "extra wrong", row["extra_wrong"])
    print("PASS 10,000 open decisions, 16 panels, 2 summary tables and the strict example.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    main()

