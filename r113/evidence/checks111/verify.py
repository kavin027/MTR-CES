"""Read-only sensitivity checks for archived outcomes, timing and registration draws."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETTINGS = ("full", "cap10")
SHORT = {"BANKING77": "BANK", "HWU64": "HWU", "SNIPS": "SNIPS", "QIC": "QIC",
         "Curekart": "Cure", "SOFMattress": "SOF", "MICCS": "MICCS", "ACID": "ACID"}
SYSTEMS = ("RT", "SCA", "InCA", "DLNR")


def read(name):
    path = ROOT / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(path, columns):
    rows = {}
    for r in read(path):
        key = tuple(r[k] for k in columns.split())
        assert key not in rows
        rows[key] = r
    return rows


def dlnr(reference):
    counts = defaultdict(Counter)
    for row in read("parser105/outcomes.csv"):
        state = row["DLNR_state"]
        assert state in ("valid", "recovered", "unresolved", "ambiguous")
        bad = state in ("unresolved", "ambiguous")
        n, r, f, d = (int(row[k]) for k in ("n", "RT", "FT", "DLNR_new"))
        assert n > 0 and {r, f, d} <= {0, 1} and not (bad and d)
        counts[row["budget"], SHORT[row["task"]]].update(
            n=n, unresolved=n * bad, rt_on_unresolved=n * bad * r,
            net_on_resolved=n * (not bad) * (r - d), net_all=n * (r - d),
            rt=n * r, dlnr=n * d, fallback=n * (f if bad else d))
    fallback = index("parser105/fallback.csv", "budget task parser backup")
    result = {}
    for s in SETTINGS:
        group = []
        for task in SHORT.values():
            a = counts[s, task]
            for method, key in (("RT", "rt"), ("DLNR", "dlnr")):
                ref = reference[s, task, method]
                assert (a["n"], a[key]) == (int(ref["n"]), int(ref["correct"]))
            hybrid = fallback[s, task, "new", "FT"]
            assert (a["unresolved"], a["fallback"]) == (int(hybrid["eligible"]), int(hybrid["hits"]))
            assert a["rt_on_unresolved"] + a["net_on_resolved"] == a["net_all"]
            group.append(a)
        total = Counter()
        for item in group:
            total.update(item)
        assert total["n"] == 25263 and total["net_all"] == total["rt"] - total["dlnr"]
        result[s] = {k: total[k] for k in ("n", "unresolved", "rt_on_unresolved",
                                         "net_on_resolved", "net_all")}
        for key in ("rt", "dlnr", "fallback"):
            result[s][key + "_mean_pct"] = round(mean(100 * a[key] / a["n"] for a in group), 8)
    return result


def p95(values):
    values = sorted(values)
    pos = 0.95 * (len(values) - 1)
    lo = int(pos)
    return values[lo] + (pos - lo) * (values[lo + 1] - values[lo])


def metrics(rows):
    assert len(rows) == 128 and all(set(passes) == {0, 1, 2} for passes in rows.values())
    assert all(math.isfinite(x) and x > 0 for passes in rows.values() for x in passes.values())
    return (p95(median(p.values()) for p in rows.values()),
            p95(x for p in rows.values() for x in p.values()))


def systems(reference):
    times = defaultdict(lambda: defaultdict(dict))
    for r in chain(read("external/timing.csv"), read("systems8/extra_timing.csv")):
        cell = times[r["budget"], r["task"], r["method"]][int(r["row"])]
        rep = int(r["pass"])
        assert rep not in cell
        cell[rep] = float(r["ms"])
    assert len(times) == 64
    results = {}
    for s in SETTINGS:
        panel = {}
        for name, short in SHORT.items():
            positions = set(times[s, name, "RT"])
            panel[name] = {}
            for m in SYSTEMS:
                rows = times[s, name, m]
                assert set(rows) == positions
                pair = metrics(rows)
                assert abs(pair[0] - float(reference[s, short, m]["p95_detail"])) < 1e-6
                panel[name][m] = pair
        results[s] = {}
        for j, mode in enumerate(("request_medians", "calls")):
            leads = sum(row["RT"][j] < min(row[k][j] for k in SYSTEMS[1:]) for row in panel.values())
            results[s][mode] = dict(rt_fastest=leads, qic_ms={
                k: round(panel["QIC"][k][j], 8) for k in ("RT", "SCA")})
    return results


def common_encoder():
    methods = ("CES", "FW4")
    times = defaultdict(lambda: defaultdict(dict))
    for r in read("efficiency/timing.csv.gz"):
        if r["mode"] != "raw" or r["method"] not in methods:
            continue
        assert r["task"] != "ACID" and r["match"] == "1"
        cell = times[r["setting"], r["task"], r["method"]][int(r["rank"])]
        rep = int(r["rep"])
        assert rep not in cell
        cell[rep] = int(r["ns"]) / 1e6
    for r in read("matched8/acid_ns.csv"):
        for m in methods:
            rows = times[r["setting"], "ACID", m]
            rows[len(rows)] = {p: int(r[f"{m}_raw_{p + 1}"]) / 1e6 for p in range(3)}
    assert len(times) == 32
    panels = index("matched8/panels.csv", "setting task method")
    means = index("matched8/table11.csv", "setting method")
    results = {}
    for s in SETTINGS:
        results[s] = {}
        for m in methods:
            values = []
            for name in SHORT:
                pair = metrics(times[s, name, m])
                assert abs(pair[0] - float(panels[s, name, m]["text"])) < 1e-8
                values.append(pair)
            med, calls = map(mean, zip(*values, strict=True))
            assert abs(med - float(means[s, m]["raw_ms"])) < 1e-8
            results[s]["RT" if m == "CES" else m] = dict(
                request_medians_ms=round(med, 8), calls_ms=round(calls, 8))
    return results


def registry_draws():
    counts = defaultdict(Counter)
    for row in read("coverage/sensitivity.csv"):
        if row["study"] != "registry":
            continue
        assert row["setting"] == "cap10"
        a, b, c, d, n = (int(row[k]) for k in ("NE", "NT", "RE", "RT", "n"))
        counts[row["dataset"], int(row["variant"])].update(
            n=n, acc=n * (d - b), interaction=n * (d - c - b + a))
    original = index("flow/counts.csv", "dataset setting pair")
    names = sorted(set(SHORT) - {"ACID"})
    assert set(counts) == {(name, i) for name in names for i in range(6)}
    by_catalog = {}
    for name in names:
        ref = original[name, "cap10", "RN"]
        n = int(ref["n"])
        assert all(counts[name, i]["n"] == n for i in range(6))
        assert counts[name, 0]["interaction"] == int(ref["I_n"])
        by_catalog[name] = {"n": n}
        for field in ("acc", "interaction"):
            by_catalog[name][field] = [counts[name, j][field] for j in range(1, 6)]
    result = {"net_counts": by_catalog}
    for field in ("acc", "interaction"):
        values = [x for task in by_catalog.values() for x in task[field]]
        result[field] = dict(positive=sum(x > 0 for x in values), zero=values.count(0),
                             negative=sum(x < 0 for x in values))
    miccs = by_catalog["MICCS"]
    result["miccs_interaction_pp"] = [round(100 * x / miccs["n"], 8) for x in miccs["interaction"]]
    return result


def figure_three():
    # Joint correctness records recover the two group sizes, not individual margins.
    totals = Counter()
    for r in read("mechanisms/patterns.csv"):
        if r["catalog"] == "MICCS" and r["setting"] == "cap10" and r["NE"] == r["RE"] == "1":
            n, nt, rt = (int(r[k]) for k in ("n", "NT", "RT"))
            totals.update(n11=n, N=n * (nt > rt), R=n * (rt > nt))
    flow = index("flow/counts.csv", "dataset setting pair")["MICCS", "cap10", "RN"]
    assert (totals["n11"], totals["R"], totals["N"]) == tuple(
        int(flow[k]) for k in ("n11", "X_only", "R_only"))
    terms = index("competition/margin_terms.csv", "budget comparator subset kept_by")
    result = dict(both_edges_correct=totals["n11"])
    for keeper, lost in (("R", "N"), ("N", "R")):
        r = terms["cap10", "N", "both", keeper]
        assert r["lost_by"] == lost and int(r["n11"]) == totals["n11"]
        split = {k: int(r[k]) for k in ("initial", "reference", "rival", "ties")}
        assert sum(split.values()) == int(r["count"]) == totals[keeper]
        result[keeper + "T_only"] = dict(n=totals[keeper], **split)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with summary.json")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    ref = index("parser105/table5.csv", "setting catalog system")
    result = dict(dlnr=dlnr(ref), system_p95=systems(ref), common_encoder_p95=common_encoder(),
                  cap10_registry=registry_draws(), miccs_cap10=figure_three())
    if args.check:
        assert result == json.loads((HERE / "summary.json").read_text(encoding="utf-8-sig")), (
            "Summary differs from the archive. Run without --check to print recalculated values.")
        print("PASS DLNR, system and FW4 P95, 35 additional registrations and MICCS reversals.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

