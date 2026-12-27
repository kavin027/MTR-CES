"""Read-only checks for Table 2, MICCS intent resampling and FW4 accuracy."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETTINGS = ("full", "cap10")
if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def joint(path, decision):
    """Reduce each source to the four joint RT/FW4 correctness outcomes."""
    counts = defaultdict(lambda: defaultdict(Counter))
    for r in rows(path):
        if decision:
            pair, n = (r["pattern"][0], r["pattern"][9]), int(r["count"])
        else:
            pair, n = (r["RT"], r["FW4"]), int(r["n"])
        assert n > 0 and set(pair) <= {"0", "1"}
        counts[r["setting"], r["catalog"]][int(r["stratum"])][pair] += n
    # decision/strata.csv uses one-based dense ranks of represented labels.
    return {key: [block[i] for i in sorted(block)] for key, block in counts.items()}


def panels():
    manifest = rows(HERE / "manifest.csv")
    data = {r["catalog"]: r for r in manifest}
    assert len(data) == len(manifest) == 8
    cols = ("registered_intents", "evaluated_intents", "full", "cap10", "requests")
    assert [sum(int(r[k]) for r in manifest) for k in cols] == [400, 391, 34772, 3786, 25263]
    counts = joint("decision/strata.csv", True)
    assert set(counts) == {(s, c) for s in SETTINGS for c in data}
    assert counts == joint("controls109/four.csv", False), "RT/FW4 joint outcomes differ"
    widths = rows("pools/width.csv") + rows("selection/acid_pools/width.csv")
    fp = json.loads((ROOT / "registries110/fingerprints.json").read_text(encoding="utf-8"))
    assert set(fp) == {"SNIPS", "QIC", "MICCS"}
    rates = {}
    for c, r in data.items():
        reg, evaluated, full, cap, n = (int(r[k]) for k in cols)
        assert 0 < evaluated <= reg <= cap <= min(full, 10 * reg), c
        # At width K the audit gives the number of intents with size <= K.
        audits = sorted((int(a["K"]), int(a["already_full"]), int(a["class_count"]),
                         int(a["queries"])) for a in widths if a["task"] == c)
        assert [a[0] for a in audits] == [3, 4, 6, 10], c
        low = high = last_k = last_count = 0
        for k, covered, classes, queries in audits:
            assert (classes, queries) == (reg, n) and last_count <= covered <= reg, c
            low += (covered - last_count) * (last_k + 1)
            high += (covered - last_count) * k
            last_k, last_count = k, covered
        remaining = reg - last_count
        assert low + 10 * remaining <= cap <= high + 10 * remaining, c
        assert full >= cap + remaining, c
        source = "fingerprint" if c in fp else "reported_only"
        cap_source = "cap_rule" if low == high else "reported_only"
        if c in fp:
            assert fp[c]["counts"] == [full, cap, n], c
            cap_source += "+fingerprint"
        assert (r["full_evidence"], r["cap10_evidence"]) == (source, cap_source), c
        for s in SETTINGS:
            strata = counts[s, c]
            table = sum(strata, Counter())
            assert len(strata) == evaluated and sum(table.values()) == n, (s, c)
            net = table["0", "1"] - table["1", "0"]
            rates[s, c] = 100 * net / n
            if (s, c) == ("full", "SNIPS"):
                assert net == 6 and n == 224
    print("Table 2: 400 registered intents, 391 evaluated, 25,263 requests per setting.")
    print("Cap-10 counts determined by widths for five catalogs. No source rosters rebuilt.")
    return data, rates


def miccs():
    values = sorted((int(r["stratum"]), int(r["net"]), int(r["n"]))
                    for r in rows("frontier110/MICCS.csv"))
    assert [i for i, _, _ in values] == list(range(17))
    cells = np.array([row[1:] for row in values], dtype=np.int64)
    assert (cells[:, 1] > 0).all() and cells.sum(axis=0).tolist() == [124, 8800]
    draw = np.random.default_rng(110).integers(17, size=(10000, 17))
    net, n = cells[draw].sum(axis=1).T
    lo, hi = np.percentile(100 * net / n, [2.5, 97.5])
    np.testing.assert_allclose([lo, hi], [-0.35567352274849573, 3.2820769315227336],
                               rtol=0, atol=1e-12)
    print(f"MICCS Cap-10, seed 110: 124/8800, sensitivity [{lo:.2f}, {hi:.2f}] pp.")


def fw4(data, rates):
    # Pinned in the article's direction, FW4 minus RT. Both files store RT minus FW4.
    expected = {
        ("full", "Mean8"): (0.08975160743864095, 0.9345892722251993),
        ("cap10", "Mean8"): (0.46295182294743953, 1.3008038822847043),
        ("full", "--"): (0.08390550159090121, 0.9385759647866215),
        ("cap10", "--"): (0.4708881403027295, 1.293866551649519),
        ("full", "SNIPS"): (-0.18997571999349758, 0.5907372876789042),
        ("cap10", "SNIPS"): (0.4934933644786978, 1.4033261173951808),
    }
    selected = [(r, "Mean8", ("delta", "lo95", "hi95")) for r in rows("effects107/fw4.csv")
                if r["catalog"] == "Mean8" and r["metric"] == "acc_pp"]
    selected += [(r, r["excluded"], ("pp", "lo", "hi")) for r in rows("frontier110/paired.csv")
                 if (r["source"], r["method"], r["vs"]) == ("RT+FW4", "RT", "FW4")
                 and r["excluded"] in ("--", "SNIPS")]
    for row, scope, cols in selected:
        s = row["setting"]
        bounds = expected.pop((s, scope))
        observations = [rates[s, c] for c in data if c != scope]
        assert sum(v > 0 for v in observations) == (6 if s == "full" else 8) - (scope == "SNIPS")
        point, hi, lo = (-float(row[k]) for k in cols)
        np.testing.assert_allclose([point, lo, hi], [np.mean(observations), *bounds],
                                   rtol=0, atol=1e-12)
        if scope != "--":
            label = "all eight" if scope == "Mean8" else "excluding SNIPS"
            print(f"FW4 minus RT, {s}, {label}: {point:.2f} [{lo:.2f}, {hi:.2f}] pp.")
    assert not expected, expected


if __name__ == "__main__":
    catalogs, gains = panels()
    miccs()
    fw4(catalogs, gains)
    print("PASS Registry metadata, MICCS sensitivity and FW4 sources.")
