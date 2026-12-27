"""Replay equal-dataset metrics from grouped, anonymous label patterns."""

import csv
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP

HERE = Path(__file__).resolve().parent
DATASETS = ("BANKING77", "HWU64", "SNIPS", "QIC", "Curekart", "SOFMattress", "MICCS", "ACID")
METHODS = ("CES", "C", "A", "Exact")
assert __debug__, "Enable assertions."


def load(name):
    with (HERE / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def measure(name, s, rows):
    n = Counter()
    hits = {m: Counter() for m in METHODS}
    same = Counter()
    for r in rows:
        k = int(r["n"])
        label = int(r["label"])
        p = [int(r[m]) for m in METHODS]
        assert k > 0 and label >= 0 and min(p) >= 0
        for i, j in enumerate(p):
            assert j <= 1 + max([0] + p[:i])
        n[label] += k
        for m in METHODS:
            hits[m][label] += k * (r[m] == "0")
        for a, b in combinations(METHODS, 2):
            same[a, b] += k * (r[a] == r[b])
    N = sum(n.values())
    out = dict(dataset=name, setting=s, n=N, classes=len(n))
    out.update({m + "_hits": sum(hits[m].values()) for m in METHODS})
    out.update({m + "_acc": Fraction(100 * out[m + "_hits"], N) for m in METHODS})
    out.update({m + "_mr": mean(Fraction(100 * hits[m][k], n[k]) for k in n) for m in METHODS})
    out.update({a + "_" + b + "_same": same[a, b] for a, b in combinations(METHODS, 2)})
    out.update(
        {
            a + "_" + b + "_agreement": Fraction(100 * same[a, b], N)
            for a, b in combinations(METHODS, 2)
        }
    )
    return out


def summarize(rows):
    grouped = []
    for s in ("full", "cap10"):
        panels = [
            measure(d, s, [r for r in rows if r["dataset"] == d and r["setting"] == s])
            for d in DATASETS
        ]
        assert [r["n"] for r in panels] == [3080, 1076, 224, 345, 448, 248, 8800, 11042]
        assert [r["classes"] for r in panels] == [77, 64, 7, 11, 20, 20, 17, 175]
        avg = dict(dataset="Mean", setting=s)
        for k in list(panels[0])[2:]:
            vals = [r[k] for r in panels]
            avg[k] = mean(vals) if k.endswith(("_acc", "_mr", "_agreement")) else ""
        grouped.extend(panels + [avg])
    assert sum(int(r["n"]) for r in rows) == 50526
    detail = [r for r in grouped if r["dataset"] != "Mean"]
    assert [sum(r["n"] - r["CES_" + k + "_same"] for r in detail) for k in METHODS[1:]] == [
        10,
        179,
        444,
    ]
    assert sum(r["n"] - r["CES_Exact_same"] for r in detail if r["dataset"] != "ACID") == 372
    return [
        {k: (str(float(v)) if isinstance(v, Fraction) else str(v)) for k, v in r.items()}
        for r in grouped
    ]


def display(value):
    return str(Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def crosscheck(rows):
    ref = Counter()
    for r in rows:
        ref[r["dataset"], r["setting"], int(r["label"]), int(r["CES"] == "0")] += int(r["n"])
    scenarios = [
        ("../selection/patterns.csv", "task", "setting", "stratum", "CES"),
        ("../fourth/counts.csv", "task", "budget", "label", "MTR-CES"),
    ]
    for file, task, budget, label, method in scenarios:
        alt = Counter()
        for r in load(file):
            alt[r[task], r[budget], int(r[label]), int(r[method])] += int(r["n"])
        assert alt == ref, file


def main():
    counts = load("counts.csv")
    crosscheck(counts)
    metrics = summarize(counts)
    if sys.argv[1:] == ["--write"]:
        with (HERE / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=metrics[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(metrics)
    assert load("metrics.csv") == metrics
    for row in metrics:
        print(
            row["dataset"],
            row["setting"],
            *(display(row[m + "_" + a]) for a in ("acc", "mr") for m in METHODS),
        )
    for r in load("screen.csv"):
        assert int(r["cells"]) == 175 * 11042
        assert int(r["survivors"]) == 11042 - int(r["contested_decisions"]) + int(
            r["contested_cells"]
        )
        assert (
            0
            < int(r["contested_triangles"])
            <= int(r["verified_triangles"])
            <= int(r["possible_triangles"])
        )
        assert float(r["max_A_error"]) < 1e-10
        if r["setting"] == "cap10":
            assert r["verified_triangles"] == r["possible_triangles"]
            assert int(r["verified_exclusions"]) + int(r["survivors"]) == int(r["cells"])
        else:
            assert (
                r["setting"] == "full"
                and int(r["verified_cells"]) == int(r["contested_cells"]) + 175
            )
    print("PASS. Eight datasets, two settings, 50,526 decisions. CES and Exact agree on 50,082.")


if __name__ == "__main__":
    main()
