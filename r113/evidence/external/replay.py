"""Rebuild Table 5 from registered joint outcomes and timings. NumPy only."""
import csv
import io
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CATALOGS = dict(BANKING77="BANK", HWU64="HWU", SNIPS="SNIPS",
                QIC="QIC", Curekart="Cure", SOFMattress="SOF")
METHODS = ("RT", "SCA", "InCA", "DLNR")
SETTINGS = ("full", "cap10")


def data(file):
    with (HERE / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def display(x, ndigits=2):
    return str(Decimal(str(x)).quantize(Decimal(10)**-ndigits, rounding=ROUND_HALF_UP))


def compute():
    counts = defaultdict(list)
    for r in data("external.csv"):
        counts[r["task"], r["budget"]].append(r)
    times = defaultdict(dict)
    for r in data("timing.csv"):
        u = times[r["task"], r["budget"], r["method"]]
        k = int(r["row"]), int(r["pass"])
        assert k not in u and np.isfinite(float(r["ms"])) and float(r["ms"]) > 0
        u[k] = float(r["ms"])
    assert len(counts) == 12 and len(times) == 48
    flags = data("timing_match.csv")
    keys = set()
    unequal = defaultdict(int)
    affected = defaultdict(set)
    for r in flags:
        group = r["task"], r["budget"], r["method"]
        pair = int(r["row"]), int(r["pass"])
        assert pair in times[group] and (group, pair) not in keys
        assert r["agrees"] in ("0","1")
        keys.add((group,pair))
        unequal[r["method"]] += int(r["agrees"]=="0")
        if r["agrees"] == "0":
            affected[r["method"]].add((r["task"], r["budget"], int(r["row"])))
    assert [len(affected[m]) for m in METHODS] == [0,9,80,99]
    assert len(keys) == 18432 and [unequal[m] for m in METHODS] == [0,27,240,276]
    original = {(r["task"], r["budget"], r["vs"]): r for r in data("systems.csv")}
    assert len(original) == 36
    second = {(r["task"], r["setting"]): r for r in data("../efficiency/table26.csv")
              if r["method"] == "CES"}
    out = []
    # Preserve the archive's order and seed for the accuracy intervals.
    rng = np.random.default_rng(4801)
    for b in SETTINGS:
        for task, short in CATALOGS.items():
            rows = counts[task, b]
            n = sum(int(r["n"]) for r in rows)
            ids = np.linspace(0, n - 1, 128, dtype=int)
            assert len(set(ids)) == 128
            assert sum(int(r["n"]) for r in rows if r["valid"] == "0" and r["DLNR"] == "1") == 0
            ms, correct = {}, {}
            for method in METHODS:
                by_id = times[task, b, method]
                assert set(by_id) == {(i, p) for i in ids for p in range(3)}
                # Align the three passes by request index, regardless of file order.
                t = np.asarray([[by_id[i, p] for i in ids] for p in range(3)])
                ms[method] = float(np.percentile(np.median(t, axis=0), 95))
                correct[method] = sum(int(r["n"]) * int(r[method]) for r in rows)
                out.append(dict(setting=b, catalog=short, system=method, n=n,
                                correct=correct[method],
                                acc_pct=display(Decimal(100)*correct[method]/n),
                                p95_ms=display(ms[method], 1),
                                p95_detail=display(ms[method], 7),
                                **{f"pass{p+1}_p95": display(np.percentile(t[p],95),4)
                                   for p in range(3)}))
            assert correct["RT"] == int(second[task, b]["correct"])
            for method in METHODS[1:]:
                ref = original[short, b, method]
                strata = defaultdict(lambda: [0, 0, 0])
                for r in rows:
                    d = int(r["RT"]) - int(r[method])
                    strata[int(r["stratum"])][1+d] += int(r["n"])
                loss, _, fix = np.sum(list(strata.values()), axis=0)
                assert [n, correct["RT"], correct[method], fix, loss] == [
                    int(ref[k]) for k in ("n", "rt", "other", "fixes", "losses")]
                assert abs(float(ref["pp"]) - 100*(fix-loss)/n) < 1e-7
                assert abs(ms["RT"]-float(ref["rt_ms"])) < 1e-7
                assert abs(ms[method]-float(ref["other_ms"])) < 1e-7
                reps = np.zeros(10000)
                for i in sorted(strata):
                    a = np.asarray(strata[i])
                    reps += rng.multinomial(int(a.sum()), a/a.sum(), len(reps)) @ [-1,0,1]
                assert np.allclose(np.percentile(100*reps/n, [2.5,97.5]),
                                   [float(ref["lo"]),float(ref["hi"])],atol=1e-7,rtol=0)
    return out, second


def comparisons(rows, second):
    for b in SETTINGS:
        selected = [r for r in rows if r["setting"] == b]
        acc = {}
        for m in METHODS:
            group = [r for r in selected if r["system"] == m]
            assert sum(r["n"] for r in group) == 5421
            acc[m] = display(Decimal(100)*sum(r["correct"] for r in group)/5421)
        result, pct = [], []
        for task, short in CATALOGS.items():
            rt, *external = [r for r in selected if r["catalog"] == short]
            assert rt["system"] == "RT"
            high = max(r["correct"] for r in external)
            fast = min(float(r["p95_detail"]) for r in external)
            a = rt["correct"] > high
            l = float(rt["p95_detail"]) < fast
            alt = float(second[task,b]["text"]) < fast
            result.append((a,l,a and l,alt,a and alt))
            pct.append(100*(1-float(rt["p95_detail"])/fast))
        sums = list(np.sum(result,axis=0))
        assert sums == ([5,6,5,5,4] if b == "full" else [4,6,4,6,4])
        print(b, acc, "wins for Acc, P95, both, alternate P95, alternate both",
              list(map(int,sums)), "median relative P95 reduction (%)", round(float(np.median(pct)),2))


def main():
    rows, second = compute()
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    comparisons(rows, second)
    target = HERE / "table5.csv"
    if "--write" in sys.argv:
        target.write_text(s.getvalue(),encoding="utf-8",newline="\n")
    assert target.read_text(encoding="utf-8") == s.getvalue()
    print("PASS Table 5. 48 accuracy and latency cells, 18,432 observations, 36 paired accuracy contrasts.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions.")
    main()
