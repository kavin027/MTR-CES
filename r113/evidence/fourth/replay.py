"""Verify the fourth-example part of Table 16 from grouped correctness counts."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import sys

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O.")
HERE = Path(__file__).resolve().parent
TASKS = ("BANKING77", "HWU64", "SNIPS", "QIC", "Curekart", "SOFMattress", "MICCS", "ACID")
SIZES = dict(zip(TASKS, (3080, 1076, 224, 345, 448, 248, 8800, 11042), strict=True))
SETTINGS = ("full", "cap10")
METHODS = ("MTR-CES", "B4", "Line4", "H4")


def load(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def aggregate():
    # Match each reference stratum's counts of correct and incorrect MTR-CES decisions
    # against the fixed three-point results used by the other analyses.
    expected = Counter()
    for item in load("../interpolation/joint.csv") + load("../paths/acid_paths.csv"):
        expected[item["task"], item["budget"], int(item["label"]), int(item["RT"])] += int(item["n"])
    observed = Counter()
    panels = defaultdict(dict)
    differences = Counter()
    for item in load("counts.csv"):
        task, setting = item["task"], item["budget"]
        label, n = int(item["label"]), int(item["n"])
        flags = tuple(int(item[m]) for m in METHODS)
        assert task in TASKS and setting in SETTINGS and n > 0 and label >= 0
        assert set(flags) <= {0, 1}
        d = int(item["n_Line4_H4_differ"])
        assert 0 <= d <= n
        if flags[2] != flags[3]:
            assert d == n
        elif flags[2] == 1:
            assert d == 0
        differences[task, setting] += d
        observed[task, setting, label, flags[0]] += n
        by_label = panels[task, setting]
        if label not in by_label:
            by_label[label] = np.zeros(5, dtype=np.int64)
        by_label[label] += np.array([n] + [v*n for v in flags])
    assert differences["MICCS","cap10"] == 35
    assert differences["ACID","full"] == 6 and differences["ACID","cap10"] == 13
    assert sum(differences.values()) == 96
    assert observed == expected and sum(observed.values()) == 50526
    for t in TASKS:
        full, cap = [{k: row[0] for k, row in panels[t,s].items()} for s in SETTINGS]
        assert full == cap and sum(full.values()) == SIZES[t]
    return panels


def summarize(panels):
    reference = {(r["dataset"], r["setting"]): r for r in load("../fits/table9.csv")
                 if r["selector"] == "R"}
    rows = []
    for setting in SETTINGS:
        rates = []
        for task in (*TASKS, "Average"):
            if task == "Average":
                # Each dataset contributes exactly one eighth. No pooled numerator.
                n, hits = "", [""]*4
                acc, mr = np.mean(rates, axis=0)
            else:
                grouped = np.array(list(panels[task, setting].values()))
                n, *hits = grouped.sum(axis=0)
                acc = 100. * np.array(hits) / n
                mr = 100. * (grouped[:,1:] / grouped[:,0,None]).mean(axis=0)
                rates.append((acc, mr))
            ref = reference[task, setting]
            np.testing.assert_allclose([acc[0], mr[0]], [float(ref["acc_T"]), float(ref["mr_T"])],
                                       rtol=0., atol=1.e-10)
            row = dict(dataset=task, setting=setting, n=n)
            for prefix, values in (("correct", hits), ("acc", acc), ("mr", mr)):
                row.update({f"{prefix}_{m}": v for m, v in zip(METHODS, values, strict=True)})
            rows.append(row)
    return rows


def main():
    rows = summarize(aggregate())
    if sys.argv[1:] == ["--write"]:
        with (HERE / "table16.csv").open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for row, stored in zip(rows, load("table16.csv"), strict=True):
        assert row.keys() == stored.keys()
        for k, v in row.items():
            if k.startswith(("acc_", "mr_")):
                assert abs(float(stored[k]) - v) < 1.e-10, (k, v, stored[k])
            else:
                assert str(v) == stored[k], (k, v, stored[k])
        if row["dataset"] == "Average":
            for metric in ("acc", "mr"):
                print(row["setting"], metric, *(f"{row[metric+'_'+m]:.2f}" for m in METHODS))
    print("PASS fourth-example controls, 16 panels, 50,526 decisions and two equal-dataset means.")


if __name__ == "__main__":
    main()
