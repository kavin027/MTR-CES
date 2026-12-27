"""Read-only replay and cross-checks for the public MTR-CES aggregate tables."""
import csv
import subprocess
import sys
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean, quantiles

ROOT = Path(__file__).resolve().parent
SIZES = {"Six": 5421, "MICCS": 8800}
BUDGETS = ("full", "cap10")
WIDTHS = ("3", "4", "6", "10", "all")
TASKS = ("BANKING77", "HWU64", "SNIPS", "QIC", "Curekart", "SOFMattress", "MICCS")


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def index(name, fields, *levels):
    result = {}
    for row in rows(name):
        key = tuple(row[k] for k in fields.split())
        assert key not in result, (name, "duplicate", key)
        result[key] = row
    assert set(result) == set(product(*levels)), (name, "unexpected or missing rows")
    return result


def counts(row, fields):
    return tuple(int(row[k]) for k in fields.split())


def close(value, reference, label, tol=5.1e-7):
    assert isclose(float(value), float(reference), rel_tol=0, abs_tol=tol), (label, value, reference)


def supports():
    old = index("archived_support_sizes.csv", "panel", [f"{t}-{b}" for t, b in product(TASKS, BUDGETS)])
    checks = index("shuffle/checks.csv", "task budget", TASKS, BUDGETS)
    audit = index("pools/audit.csv", "task K", TASKS, WIDTHS)
    for (task, budget), row in checks.items():
        archived = old[task + "-" + budget,]
        n, intents, cells, one, two, three, empty, repeat = counts(
            archived, "requests intents cells one two three slot_empty revisit")
        assert cells == n * intents == one + two + three
        assert empty + repeat == one + two
        assert counts(row, "n cells one two incomplete repeat") == (n, cells, one, two, empty, repeat), (task, budget)
        if budget == "full":
            for k in WIDTHS:
                a = audit[task, k]
                assert counts(a, "n comparisons") == (n, cells)
                x, y, z, skipped, revisited, short = counts(a, "one two three skipped repeat short_despite_pool")
                assert x + y + z == cells and short == x + y == skipped + revisited, (task, k)
                if k == "all":
                    assert (x, y, z, skipped, revisited) == (one, two, three, empty, repeat), task
    totals = [sum(int(r[k]) for r in old.values()) for k in "cells one two three slot_empty revisit".split()]
    assert totals == [957478, 3, 447, 957028, 275, 175], totals
    print("PASS FW supports across 14 panels: 957478 cells, 3/447/957028 with 1/2/3 vertices, 275 empty, 175 revisits.")
    return checks


def binding(checks):
    old = index("prior_binding.csv", "task budget score", SIZES, BUDGETS, "NE NT RE RT pair-RE pair-RT".split())
    new = index("shuffle/summary.csv", "task budget score", SIZES, BUDGETS, "NT FT RT pair-FT pair-RT".split())
    full = index("pools/by_catalog.csv", "task K", TASKS, WIDTHS)
    draws = defaultdict(lambda: [0] * 100)
    for row in rows("shuffle/assignments.csv"):
        t, b, m = row["task"], row["budget"], row["method"]
        panel = "MICCS" if t == "MICCS" else "Six"
        assert counts(row, "n cells") == counts(checks[t, b], "n cells")
        if b == "full":
            assert int(row["own"]) == int(full[t, "all"][m.removeprefix("pair-")]), (t, b, m)
        draws[panel, b, m][int(row["rep"])] += int(row["own"]) - int(row["swap"])
    for key, r in old.items():
        panel, budget, method = key
        n = SIZES[panel]
        assert int(r["requests"]) == n
        close(float(r["ownAcc"]) - float(r["swappedAcc"]), r["drop"], key, 1.6e-6)
        close(float(r["ownMR"]) - float(r["swappedMR"]), r["dropMR"], key, 1.6e-6)
        close(100 * (float(r["fix"]) - float(r["loss"])) / n, r["drop"], key)
        if key not in new:
            continue
        for field, value in new[key].items():
            assert value == r[field], (key, field, value, r[field])
        q = quantiles(draws[key], n=40, method="inclusive")
        close(100 * q[0] / n, r["shuffle025"], key)
        close(100 * q[-1] / n, r["shuffle975"], key)
        if method == "RT":
            diff = [x - y for x, y in zip(draws[key], draws[panel, budget, "NT"])]
            q = quantiles(diff, n=40, method="inclusive")
            close(100 * fmean(diff) / n, r["CESminusNearDrop"], key)
            close(100 * q[0] / n, r["diff025"], key)
            close(100 * q[-1] / n, r["diff975"], key)
    print("PASS Seven-dataset assignment checks with 12 shared rows, assignment quantiles and four RT-minus-NT drop contrasts.")
    return new


def breadth():
    old = index("prior_breadth.csv", "panel K", SIZES, WIDTHS)
    new = index("pools/table.csv", "panel K", SIZES, WIDTHS)
    for key, r in old.items():
        ne, nt, re, rt, st = counts(new[key], "NE NT RE RT ST")
        assert counts(r, "NE NT RE RT spread") == (ne, nt, re, rt, st), key
        assert counts(r, "edge filled interaction") == (re - ne, rt - nt, rt - nt - re + ne), key
    intervals = index("prior_breadth_intervals.csv", "panel measure", SIZES,
                      "edge filled interaction spread relative".split())
    for (p, measure), row in intervals.items():
        n = SIZES[p]
        def value(k):
            r = old[p, k]
            if measure == "relative":
                return int(r["RT"]) - int(r["spread"])
            return int(r[measure])
        net = value("all") - value("10")
        assert counts(row, "n net") == (n, net), (p, measure)
        close(row["estimate"], 100 * net / n, (p, measure), 1e-8)
        assert float(row["low"]) <= float(row["estimate"]) <= float(row["high"])
    print("PASS Seven-dataset pool checks with 10 shared pool rows and 10 archived All-minus-10 estimates.")
    return new


def steps(summary, pools):
    prior = index("prior_steps.csv", "task budget contrast", SIZES, BUDGETS,
                  "FR_FF RR_RF RF_FF RR_FR RR_FF interaction".split())
    intervals = index("prior_intervals.csv", "task budget contrast", SIZES, BUDGETS, ("E-H", "H-T", "RF-FR"))
    for (p, b, c), row in intervals.items():
        n = SIZES[p]
        assert int(row["n"]) == n
        for field, pp in (("units", "pp"), ("lo_count", "lo_pp"), ("hi_count", "hi_pp")):
            close(100 * float(row[field]) / n, row[pp], (p, b, c, field), 1e-8)
        assert float(row["lo_pp"]) <= float(row["pp"]) <= float(row["hi_pp"])
    for (p, b, c), row in prior.items():
        n, fix, loss, net = counts(row, "n fix loss net")
        assert n == SIZES[p]
        if c != "interaction":
            assert fix - loss == net
        close(100 * net / n, row["pp"], (p, b, c), 1e-8)
        assert float(row["lo"]) <= float(row["pp"]) <= float(row["hi"])
    for p, b in product(SIZES, BUDGETS):
        def net(c):
            return int(prior[p, b, c]["net"])
        assert net("FR_FF") + net("RR_FR") == net("RF_FF") + net("RR_RF") == net("RR_FF")
        assert net("interaction") == net("RR_RF") - net("FR_FF")
        assert net("RF_FF") - net("FR_FF") == int(intervals[p, b, "RF-FR"]["units"])
        lead = float(summary[p, b, "RT"]["ownAcc"]) - float(summary[p, b, "FT"]["ownAcc"])
        close(lead, 100 * net("RR_FF") / SIZES[p], (p, b), 1.1e-6)
        if b == "full":
            assert counts(prior[p, b, "RR_FF"], "fix loss net") == counts(pools[p, "all"], "fix loss RT_minus_FT")
    print("PASS Archived step decompositions and interval arithmetic for four panel/setting combinations.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions. Remove -O and unset PYTHONOPTIMIZE.")
    for folder in ("pools", "shuffle", "interpolation", "interaction", "paths", "fits", "ties", "competition", "geometry", "efficiency", "external", "selection", "flow", "fourth", "wider", "coverage", "cappool", "matched8"):
        subprocess.run([sys.executable, "-B", "replay.py"], cwd=ROOT / folder, check=True)
    steps(binding(supports()), breadth())
    from compact import completion, exch, timed, wider
    assert [len(list(fn())) for fn in (exch, completion, timed, wider)] == [3, 10, 5, 4]
    for name in ('decision','mechanisms'):
        subprocess.run([sys.executable,'-B',str(ROOT/name/'verify.py')]+(['--check'] if name=='checks111' else []),cwd=ROOT/name,check=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'mechanisms'/'fixed_dimension.py')],cwd=ROOT/'mechanisms',check=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'decision'/'crossings.py')],cwd=ROOT/'decision',check=True)
    subprocess.run([sys.executable,"-B","replay.py"],cwd=ROOT/"systems8",check=True)
    subprocess.run([sys.executable,"-B","summary.py"],cwd=ROOT/"systems8",check=True)
    subprocess.run([sys.executable,"-B","replay.py"],cwd=ROOT/"parser105",check=True)
    for name in ('risk106','witness106','robust106'):
        subprocess.run([sys.executable,'-B','replay.py'],cwd=ROOT/name,check=True)
    subprocess.run([sys.executable,"-B","paired.py"],cwd=ROOT/"robust106",check=True)
    for name in ('support107', 'effects107'):
        subprocess.run([sys.executable, '-B', str(ROOT / name / 'verify.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-B', str(ROOT / 'angle107.py')], cwd=ROOT, check=True)
    for script in ('decision108/verify.py','support108/verify.py','mechanism108/verify.py','mechanism108/fourth.py','angle108/verify.py'):
        subprocess.run([sys.executable, '-B', str(ROOT / script)], cwd=ROOT, check=True)
    for name in ('groups109','hybrid109','encoder109','controls109','product110','frontier110','scale111','strata111','checks111','bounds112','sides112','provenance112','scope113'):
        subprocess.run([sys.executable,'-B',str(ROOT/name/'verify.py')]+(['--check'] if name=='checks111' else []),cwd=ROOT, check=True)
    from article import build
    build()
    print("PASS All public aggregate checks.")
