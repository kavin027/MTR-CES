"""Read-only replay of the eight-dataset matched timing comparison (Table 11)."""

import csv
import gzip
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O.")

HERE = Path(__file__).resolve().parent
TASKS = ("BANKING77", "HWU64", "SNIPS", "QIC", "Curekart", "SOFMattress", "MICCS", "ACID")
SIZES = dict(zip(TASKS, (3080, 1076, 224, 345, 448, 248, 8800, 11042)))
SETTINGS = ("full", "cap10")
METHODS = ("Near3", "FW3", "FT", "CES", "FW4")
OTHERS = tuple(m for m in METHODS if m != "CES")
MODES = ("cached", "raw")
PANELS = tuple(product(TASKS, SETTINGS))
CES = METHODS.index("CES")


def read(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE / name, "rt", newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def index(name, columns, *levels):
    result = {}
    for row in read(name):
        key = tuple(row[c] for c in columns.split())
        assert key not in result, (name, key)
        result[key] = row
    assert set(result) == set(product(*levels)), name
    return result


def check(row, cols, values):
    actual = [float(row[c]) for c in cols.split()]
    np.testing.assert_allclose(actual, values, atol=1e-9, rtol=0, err_msg=str(row))


def scores():
    # Anonymous correctness-pattern frequencies within each reference intent.
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(6, dtype=np.int64)))
    for source in ("../efficiency/paired.csv", "../coverage/ac_fw.csv"):
        for row in read(source):
            key = (row.get("task", "ACID"), row["setting"])
            label = row.get("stratum", row.get("label"))
            n = int(row["n"])
            assert n > 0 and all(row[m] in ("0", "1") for m in METHODS)
            counts[key][label] += n * np.array([1] + [int(row[m]) for m in METHODS])
    assert set(counts) == set(PANELS)
    for task in TASKS:
        assert {k: a[0] for k, a in counts[task, "full"].items()} == {
            k: a[0] for k, a in counts[task, "cap10"].items()
        }
    for task, setting in PANELS:
        table = np.array(list(counts[task, setting].values()))
        n, *hits = table.sum(axis=0)
        assert n == SIZES[task]
        mr = 100 * (table[:, 1:] / table[:, :1]).mean(axis=0)
        yield np.column_stack((np.full(len(METHODS), n), hits, 100 * np.array(hits) / n, mr))


def durations():
    # Axes are paired timing position, pass, method, input mode. Values are ns.
    data = {key: np.zeros((128, 3, 5, 2), dtype=np.int64) for key in PANELS}
    for r in read("../efficiency/timing.csv.gz"):
        a = data[r["task"], r["setting"]]
        i, p, slot = (int(r[k]) for k in ("rank", "rep", "slot"))
        m, h = METHODS.index(r["method"]), MODES.index(r["mode"])
        assert r["task"] != "ACID" and 0 <= i < 128 and 0 <= p < 3 and 0 <= slot < 5
        assert m == ((127 - i if p == 1 else i) + p + slot) % 5
        assert not a[i, p, m, h] and r["match"] == "1" and int(r["ns"]) > 0
        a[i, p, m, h] = int(r["ns"])
    rows = list(read("acid_ns.csv"))
    assert len(rows) == 256
    for s in SETTINGS:
        sub = [r for r in rows if r["setting"] == s]
        assert len(sub) == 128
        for m, h, p in product(range(5), range(2), range(3)):
            col = f"{METHODS[m]}_{MODES[h]}_{p + 1}"
            data["ACID", s][:, p, m, h] = [int(r[col]) for r in sub]
    assert all((a > 0).all() for a in data.values())
    return data


def replay():
    panels = index("panels.csv", "task setting method", TASKS, SETTINGS, METHODS)
    pairs = index("paired_times.csv", "task setting mode vs", TASKS, SETTINGS, MODES, OTHERS)
    acid = index("acid_checks.csv", "task setting method mode", ["ACID"], SETTINGS, METHODS, MODES)
    reference = index("../coverage/comparison.csv", "dataset setting method",
                      (*TASKS, "Average"), SETTINGS, METHODS)
    data = durations()
    resample = np.random.default_rng(2117).integers(0, 128, size=(5000, 128))
    results, differences = defaultdict(list), defaultdict(list)
    for (task, s), quality in zip(PANELS, scores(), strict=True):
        medians = np.median(data[task, s] / 1e6, axis=1)
        p95 = np.percentile(medians, 95, axis=0)
        for j, method in enumerate(METHODS):
            key = task, s, method
            check(panels[key], "n correct acc mr search text unmatched", [*quality[j], *p95[j], 0])
            check(reference[key], "acc mr", quality[j, 2:])
            results[s, method].append([*quality[j, 2:], *p95[j]])
            if task == "ACID":
                for h, mode in enumerate(MODES):
                    r = acid[task, s, method, mode]
                    assert r["status"] == "pass"
                    check(r, "requests passes units changed_calls changed_requests p95_ms",
                          [128, 3, 384, 0, 0, p95[j, h]])
        # Use identical draws across methods within a panel. Recompute each P95 before subtraction.
        for h, mode in enumerate(MODES):
            draws = [np.percentile(medians[:, j, h][resample], 95, axis=1) for j in range(5)]
            for j, method in enumerate(METHODS):
                if j == CES:
                    continue
                delta = p95[CES, h] - p95[j, h]
                lo, hi = np.percentile(draws[CES] - draws[j], [2.5, 97.5])
                check(pairs[task, s, mode, method], "ms lo hi", [delta, lo, hi])
                differences[s, mode, method].append([delta, lo, hi])

    summary, comparisons = [], []
    for s, m in product(SETTINGS, METHODS):
        values = np.mean(results[s, m], axis=0)
        check(reference["Average", s, m], "acc mr", values[:2])
        summary.append(dict(setting=s, method=m, acc=values[0], mr=values[1],
                            search_ms=values[2], raw_ms=values[3]))
    for s, mode, m in product(SETTINGS, MODES, OTHERS):
        delta, lo, hi = np.array(differences[s, mode, m]).T
        comparisons.append(dict(setting=s, mode=mode, vs=m, mean_delta_ms=delta.mean(),
                                faster=(delta < 0).sum(), tie=(delta == 0).sum(), slower=(delta > 0).sum(),
                                ci_faster=(hi < 0).sum(), ci_zero=((lo <= 0) & (0 <= hi)).sum(),
                                ci_slower=(lo > 0).sum()))
    return summary, comparisons


def main():
    summary, comparisons = replay()
    for name, records, keys in (("table11.csv", summary, 2), ("contrasts.csv", comparisons, 3)):
        for actual, expected in zip(records, read(name), strict=True):
            assert actual.keys() == expected.keys()
            assert all(actual[k] == expected[k] for k in list(actual)[:keys])
            fields = list(actual)[keys:]
            values = [actual[k] for k in fields]
            check(expected, " ".join(fields), values)
            print(*list(actual.values())[:keys], *(f"{v:.6f}" if isinstance(v, float) else v for v in values))
    print("PASS Table 11. 16 panels, 50,526 evaluation decisions per method, 61,440 calls, 128 paired intervals.")


if __name__ == "__main__":
    main()
