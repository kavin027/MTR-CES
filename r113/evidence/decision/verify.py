"""Read-only validation of the aggregate decision analysis. Python 3 and NumPy."""
import csv
import os
from collections import defaultdict
from itertools import product
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from witness import exact_example
from direction import test

ROOT = Path(__file__).resolve().parent
DATASETS = "BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID".split()
METHODS = "R I N FT FS A".split()
PANELS = ("full", "cap10")
OTHERS = METHODS[1:5]
TOL = 1e-10
DRAWS = 10000


def grouped(name, keys="setting catalog", many=False):
    result = defaultdict(list) if many else {}
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        for entry in csv.DictReader(f):
            key = tuple(entry[k] for k in keys.split())
            if many:
                result[key].append(entry)
            else:
                assert key not in result
                result[key] = entry
    return result


def eq(row, **values):
    for k, v in values.items():
        if not np.isclose(float(row[k]), v, atol=1e-10, rtol=0):
            raise AssertionError((row["catalog"], row["setting"], k, row[k], v))


def decode(items, width):
    bits = [r["pattern"] for r in items]
    assert len(set(bits)) == len(items) and all(len(code) == width and set(code) <= {"0", "1"} for code in bits)
    counts = np.array([int(v["count"]) for v in items], dtype=np.int64)
    assert np.all(counts > 0)
    return np.array([[i == "1" for i in code] for code in bits]), counts


def bootstrap(histogram, rng):
    # Each draw retains the number of observed requests from every reference intent.
    by_class = defaultdict(list)
    for row in histogram:
        by_class[int(row["stratum"])].append(row)
    n = sum(int(r["count"]) for r in histogram)
    k = len(by_class)
    correct = np.zeros(6, dtype=np.int64)
    recall = np.zeros(6)
    resampled = np.zeros((DRAWS, 5, 2))
    for i in range(1, k + 1):
        group = sorted(by_class[i], key=lambda r: r["pattern"])
        bits, counts = decode(group, 15)
        a = np.array([int(r["anchor_correct"]) for r in group])
        assert np.all((0 <= a) & (a <= counts))
        five = bits[:, :5].astype(np.int64)
        m = counts.sum()
        hits = np.append(counts @ five, a.sum())
        correct += hits
        recall += hits / m
        draws = rng.multinomial(m, counts/m, size=DRAWS) @ five if len(group) > 1 else m * five[0]
        resampled[:, :, 0] += draws / n
        resampled[:, :, 1] += draws / (m*k)
    return n, correct, 100*recall/k, 100*resampled


def geometry(items, row):
    bits, counts = decode(items, 13)
    active, crude, all_w, cert, independent, seq, joint, possible, shares, tight, ok, same, r_ok = bits.T
    assert np.all(~crude | all_w) and np.all(~all_w | cert)
    assert np.all(cert | active) and np.all(~cert | same)
    assert np.all(~independent | seq) and np.all(~cert | seq)
    assert np.all(~seq | joint) and np.all(~joint | possible)
    assert np.all(~joint | same) and np.all(~same | (ok == r_ok))
    new = active & cert

    def count(mask):
        return counts[mask].sum()

    eq(row, n=counts.sum(), already=count(~active), active=count(active), possible=count(active & possible),
       fail_second=count(active & ~possible), scalar=count(active & crude), all_weights=count(active & all_w),
       novel=count(new), allbound=count(cert), seq=count(seq & active), indep=count(independent & active),
       extra_seq=count(active & seq & ~independent), refit=count(active & joint & ~seq),
       attainable_miss=count(active & possible & ~joint), actual_safe=count(active & joint),
       uncertain=count(~joint), uncertain_keep=count(~joint & same), r_not_o=count(~same),
       r_worse=count(~same & ok), r_better=count(~same & r_ok), W_true=count(new & ok),
       W_wrong=count(new & ~ok), W_omits_b=count(new & ~shares))
    return count(ok), count(same), count(r_ok), count(cert & ok), count(~cert)


def paired(items, row, moments, r_hits, x_hits, guaranteed, free, n, gate):
    bits, counts = decode(items, 11)
    active, cert, correct_o, to_o, from_o, same, r, x, better, worse, changed = bits.T

    def count(mask):
        return counts[mask].sum()

    assert counts.sum() == n and count(r) == r_hits and count(x) == x_hits
    assert count(correct_o & cert) == guaranteed and count(~cert) == free
    assert np.all(~cert | to_o) and np.all(~same | ((to_o == from_o) & (r == x)))
    assert np.all(~(r & x) | same) and np.all(~(from_o & to_o) | same)
    assert np.all(~from_o | (correct_o == x)) and np.all(~to_o | (correct_o == r))
    assert np.all(~(better & worse))
    eq(moments, same_anchor=count(from_o))
    eq(gate, active=count(active), novel=count(active & cert), W_true=count(active & cert & correct_o),
       r_not_o=count(~to_o), r_better=count(~to_o & r),r_worse=count(~to_o & correct_o))
    new = active & cert & ~from_o
    assert np.all(~new | ~same)
    fix, harm = r & ~x, x & ~r
    f, h = count(fix), count(harm)
    nf, nh = count(fix & new), count(harm & new)
    lo = 100*(guaranteed-x_hits)/n
    hi = lo + 100*free/n
    eq(row, n=n, all_n=count(~same), all_fix=f, all_harm=h, all_net=f-h, all_ww=count(~same & ~(r | x)),
       all_pp=100*(f-h)/n, new_n=count(new), new_fix=nf, new_harm=nh, new_net=nf-nh,
       new_ww=count(new & ~(r | x)), new_pp=100*(nf-nh)/n, lbound=lo, ubound=hi,
       own_better_fix=count(better & fix), own_better_harm=count(better & harm),
       own_same_harm=count(harm & ~(better | worse)), own_worse_harm=count(harm & worse),
       rival_changed_harm=count(harm & changed), true_better=count(better))
    assert guaranteed <= r_hits <= guaranteed + free


def intervals(row, j, samples):
    diff = samples[:, 0] - samples[:, j]
    lo, hi = np.quantile(diff, [0.025, 0.975], axis=0)
    eq(row, acc_lo=lo[0], acc_hi=hi[0], mr_lo=lo[1], mr_hi=hi[1])


def combine(table, key, selected, means=(), skip=()):
    rows = [table[key[:1] + (task,) + key[2:]] for task in selected]
    for field in rows[0]:
        if field in ("setting", "catalog", "method") or field in skip:
            continue
        vector = [float(r[field]) for r in rows]
        eq(table[key], **{field: np.mean(vector) if field in means else sum(vector)})


def main():
    assert __debug__, "Run without -O"
    rng = np.random.default_rng(10001)
    hist = grouped("strata", many=True)
    events = grouped("events", many=True)
    comments = grouped("contrasts", "setting catalog method", many=True)
    moments = grouped("moments", "setting catalog method")
    performance = grouped("performance", "setting catalog method")
    pairs = grouped("pairs", "setting catalog method")
    cert = grouped("certificate")
    residuals = grouped("residuals", "setting catalog residual")
    assert set(hist) == set(events) == set(product(PANELS, DATASETS))
    assert set(comments) == set(product(PANELS, DATASETS, OTHERS))
    assert set(moments) == set(product(PANELS, DATASETS, METHODS))
    assert len(performance) == 120 and len(pairs) == 80 and len(cert) == 20
    assert len(residuals) == 208
    for (s,t,name), row in residuals.items():
        entries = 6 if name in ("margin_identity_absolute_error","negative_own_regret","negative_rival_slack") else 1
        eq(row, n=entries*int(cert[s,t]["n"]), above_tol=0)
        assert float(row["max_violation"]) == max(0., float(row["max_signed"])) <= TOL
    for s in PANELS:
        boot = {}
        for t in DATASETS:
            n, hits, mr, boot[t] = bootstrap(hist[s,t], rng)
            ok, aligned, r_ok, guaranteed, free = geometry(events[s,t], cert[s,t])
            eq(cert[s,t], n=n)
            assert ok == hits[5] and r_ok == hits[0]
            eq(moments[s,t,"A"], same_anchor=n)
            eq(moments[s,t,"R"], same_anchor=aligned)
            ref = moments[s,t,"A"]
            for j, m in enumerate(METHODS):
                obs = moments[s,t,m]
                eq(obs,n=n,correct=hits[j])
                own, rival = float(obs["sum_own"]), float(obs["sum_rival"])
                eq(performance[s,t,m], n=n,correct=hits[j],acc=100*hits[j]/n,mr=mr[j],
                   consistency=100*int(obs["same_anchor"])/n,own_mse=own/n,margin=(rival-own)/n,
                   own_regret=(own-float(ref["sum_own"]))/n,rival_regret=(rival-float(ref["sum_rival"]))/n)
                if m in OTHERS:
                    paired(comments[s,t,m], pairs[s,t,m], obs, hits[0], hits[j], guaranteed, free, n, cert[s,t])
                    eq(pairs[s,t,m], mr=mr[0]-mr[j])
                    intervals(pairs[s,t,m], j, boot[t])
        for group in ("Mean8","Other7"):
            selected = [t for t in DATASETS if group == "Mean8" or t != "MICCS"]
            samples = np.mean([boot[t] for t in selected],axis=0)
            combine(cert,(s,group),selected)
            for j,m in enumerate(METHODS):
                key = (s,group,m)
                combine(performance,key,selected,"acc mr consistency own_mse own_regret rival_regret margin".split())
                if m in OTHERS:
                    combine(pairs,key,selected,"all_pp new_pp mr lbound ubound".split(),"acc_lo acc_hi mr_lo mr_hi".split())
                    intervals(pairs[key], j, samples)
        a = cert[s,"Mean8"]
        print(s, "newly certified / unresolved at first edge", a["novel"], "/", a["active"],
              "correct within newly certified", a["W_true"])
    np.testing.assert_allclose(test(), [float(x) for x in exact_example()[:2]], atol=1.e-14,rtol=0)
    print("PASS decision analysis. 16 panels, 80 paired intervals for both metrics and exact examples.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    main()

