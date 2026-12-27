"""Replay retrospective margin diagnostics and paired catalog contrasts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPS = 1e-10
DRAWS = 10_000
SETTINGS = ("full", "cap10")
# Each complete pattern defines a multinomial cell, including methods
# outside a given contrast. Sorting just the compared bits changes the draws.
SOURCES = (
    ("selection/patterns.csv", "task", "Near3 CES FT FW3", "CES Near3 FW3 FT"),
    ("controls109/four.csv", "catalog", "RT B4 Line4 H4 FW4", "RT FW4"),
    ("mechanisms/patterns.csv", "catalog", "NT FT RT NE FE RE IE IT FS IS RS", "RT IT FT RE RS"),
)


def read(name):
    path = ROOT / name
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_or_check(name, rows, write):
    path = HERE / name
    if write:
        with path.open("w", encoding="ascii", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    saved = read(path)
    assert len(saved) == len(rows), name
    for line, (expected, record) in enumerate(zip(rows, saved), 2):
        assert list(record) == list(expected), (name, line)
        for key, value in expected.items():
            actual = record[key]
            if isinstance(value, (float, np.floating)):
                ok = math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-9)
            else:
                ok = actual == str(value)
            assert ok, (name, line, key, actual, value)
    print(f"Verified {name} ({len(rows)} rows)")


def completion(setting, links, cat, col, rt):
    # These ten changes include one wrong-to-wrong change. Never align
    # separately sorted archives or the two registration settings by index.
    fields = ("m_A", "m_R", "m_FT", "u_R", "u_FT")
    result = rt.copy()
    used = set()
    for row in links:
        if row["setting"] != setting:
            continue
        mask = cat == row["catalog"]
        for key in fields:
            mask &= col(key) == float(row[key])
        idx, = np.flatnonzero(mask)
        assert idx not in used and int(rt[idx]) == int(row["correct_RT"])
        used.add(idx)
        assert -EPS <= float(row["u_C"]) <= float(row["u_R"]) + EPS
        result[idx] = bool(int(row["correct_C"]))
    return result


def diagnostics(setting, data, links, stages, tables):
    sub = [x for x in data if x["setting"] == setting]
    cat = np.array([x["catalog"] for x in sub])
    cats = sorted(set(cat.tolist()))
    assert len(sub) == 25263 and len(cats) == 8

    def col(key):
        return np.array([float(x[key]) for x in sub])

    methods = ("R", "I", "N", "FT")
    a = col("m_A")
    m = {k: col("m_" + k) for k in methods}
    u = {k: col("u_" + k) for k in methods}
    nu = {k: col("nu_" + k) for k in methods}
    lower = {k: a - u[k] for k in methods}
    upper = {k: a + nu[k] for k in methods}
    assert min(abs(a)) > EPS and np.array_equal(a > 0, col("correct_A"))
    for k in methods:
        assert np.allclose(upper[k] - u[k], m[k], rtol=0, atol=2e-12)
        assert min(abs(m[k])) > EPS and np.array_equal(m[k] > 0, col("correct_" + k))
        assert min(u[k]) >= -EPS and min(nu[k]) >= -EPS
        assert min(abs(lower[k])) > EPS and min(abs(upper[k])) > EPS
        assert not np.any((lower[k] > EPS) & (m[k] < 0))
        assert not np.any((upper[k] < -EPS) & (m[k] > 0))
    anchor, rt, it, ft = a > 0, m["R"] > 0, m["I"] > 0, m["FT"] > 0
    c = completion(setting, links, cat, col, rt)
    assert not np.any(((upper["R"] < -EPS) & c) | ((lower["R"] > EPS) & ~c))

    # Under a joint annotated-cost hit, exchanging only those costs must
    # preserve these well-separated signs. This checks consistency.
    joint = (u["FT"] <= EPS) & (u["R"] <= EPS)
    flips = joint & (rt != ft)
    change = u["FT"] - u["R"]
    assert np.all(abs(change[joint]) <= EPS)
    for original, swapped in [(m["R"], m["R"] - change), (m["FT"], m["FT"] + change)]:
        assert np.all(abs(original[flips]) > 3e-5)
        assert np.all(abs(swapped[flips]) > 3e-5)
        assert np.all((original[flips] > 0) == (swapped[flips] > 0))
    lost = ft & ~rt
    assert not np.any(joint & lost & (anchor | c))
    stage_counts = Counter()
    for row in stages:
        if row["setting"] == setting and row["FT_ok"] == "1" and row["RT_ok"] == "0":
            stage_counts[row["catalog"], int(row["annotated_stage"])] += int(row["n"])
    for name in cats:
        assert sum(stage_counts[name, j] for j in range(4)) == int(sum(joint & lost & (cat == name)))
    print(setting, "joint hits, fixes, losses, first crossings (edge, step, refit, none)",
          int(joint.sum()), int((joint & rt & ~ft).sum()), int((joint & lost).sum()),
          [sum(stage_counts[d, j] for d in cats) for j in range(4)])

    for name in ["POOL"] + cats:
        mask = np.ones(len(rt), bool) if name == "POOL" else cat == name
        def count(event):
            return int((mask & event).sum())

        for alt, correct in [("A", anchor), ("R", rt)]:
            net = count(joint & correct) - count(joint & ft)
            tables["swap_A.csv"].append(dict(
                setting=setting, catalog=name, alt=alt, n=count(joint), net=net,
                pp=100 * net / int(mask.sum()), diff=count(joint & (anchor != correct))))
        for group, k, event in [
                ("RT_wrong", "R", ~rt), ("FT_to_RT_loss", "R", lost),
                ("RT_miss_losses", "R", lost & (u["R"] > EPS)),
                ("FT_wrong", "FT", ~ft), ("FT_errors_fixed_by_RT", "FT", rt & ~ft)]:
            tables["scope.csv"].append(dict(
                setting=setting, catalog=name, group=group, n=count(event),
                blocked=count(event & (upper[k] < -EPS)), open=count(event & (upper[k] > EPS)),
                A_right=count(event & anchor), C_right=count(event & c)))
        for reference, correct in [("FT", ft), ("Near3", m["N"] > 0), ("All", None)]:
            for truth in (0, 1):
                block = anchor == truth
                if correct is not None:
                    block &= correct != truth
                # Locks are sufficient for the same correctness as A.
                # Two incorrect decisions may select different labels.
                def lock(k):
                    return lower[k] > EPS if truth else upper[k] < -EPS

                q, l = lock("R"), lock("I")
                only = block & q & ~l
                tables["crossings.csv"].append(dict(
                    setting=setting, catalog=name, reference=reference, A_correct=truth,
                    n=count(block), RT_only=count(only), IT_only=count(block & ~q & l),
                    both=count(block & q & l), neither=count(block & ~q & ~l),
                    RT_only_correctness_change=count(only & (it != rt)),
                    IT_to_RT_fix=count(block & rt & ~it), IT_to_RT_loss=count(block & ~rt & it),
                    N_pass=count(block & lock("N")), FT_pass=count(block & lock("FT"))))
        for case, event in [("A+_FT+", anchor & ft), ("A-_FT-", ~anchor & ~ft),
                            ("A+_FT-", anchor & ~ft), ("A-_FT+", ~anchor & ft)]:
            tables["by_A_FT.csv"].append(dict(
                setting=setting, catalog=name, case=case, n=count(event),
                rt_ft_fix=count(event & rt & ~ft), rt_ft_loss=count(event & lost),
                rt_it_fix=count(event & rt & ~it), rt_it_loss=count(event & ~rt & it)))
    for alt in ("A", "R"):
        pp = [r["pp"] for r in tables["swap_A.csv"] if r["setting"] == setting
              and r["alt"] == alt and r["catalog"] != "POOL"]
        print(setting, alt, "minus FT, contribution across eight catalogs", np.mean(pp))
    # Check all shared correctness contrasts by catalog against the score archive.
    return {d: (int((cat == d).sum()), {k: int(((cat == d) & ok).sum())
            for k, ok in [("RT", rt), ("CES", rt), ("IT", it), ("FT", ft), ("Near3", m["N"] > 0)]})
            for d in cats}

def paired(setting, spec, records, counts, strata, output):
    path, field, pattern, contrast = spec
    terms = contrast.split()
    cells = defaultdict(Counter)
    for row in records:
        if row["setting"] == setting:
            key = row[field], int(row["stratum"])
            bits = tuple(int(row[k]) for k in pattern.split())
            assert set(bits) <= {0, 1} and int(row["n"]) > 0
            cells[key][bits] += int(row["n"])
    sizes = {key: sum(v.values()) for key, v in cells.items()}
    assert len(sizes) == 391
    if strata:
        assert sizes == strata, path
    else:
        strata.update(sizes)
    rng = np.random.default_rng(109)
    cats = sorted(counts)
    diff = np.zeros((len(cats), DRAWS + 1, len(terms) - 1))
    indices = [pattern.split().index(k) for k in terms]
    for j, name in enumerate(cats):
        n = 0
        totals = np.zeros(len(terms), dtype=np.int64)
        for key in sorted(key for key in cells if key[0] == name):
            patterns = sorted(cells[key])
            bits = np.array(patterns, dtype=np.int64)[:, indices]
            freq = np.array([cells[key][p] for p in patterns], dtype=np.int64)
            size = int(freq.sum())
            n += size
            totals += freq @ bits
            draws = np.vstack([freq, rng.multinomial(size, freq / size, size=DRAWS)])
            diff[j] += draws @ (bits[:, :1] - bits[:, 1:])
        n_raw, correct = counts[name]
        assert n == n_raw
        for t, total in zip(terms, totals):
            if t in correct:
                assert total == correct[t], (setting, name, t, total, correct[t])
        diff[j] *= 100 / n
    for index, vs in enumerate(terms[1:]):
        for excluded in ("--", "SNIPS", "MICCS", "ACID"):
            sample = diff[[d != excluded for d in cats], :, index]
            values = sample.mean(axis=0)
            lo, hi = np.percentile(values[1:], [2.5, 97.5])
            point = sample[:, 0]
            output.append(dict(
                setting=setting, source="+".join(terms), method="RT", vs=vs, excluded=excluded,
                pp=values[0], lo=lo, hi=hi, win=int((point > 1e-12).sum()),
                tie=int((abs(point) <= 1e-12).sum()), loss=int((point < -1e-12).sum())))


def intent_sensitivity(records):
    stats = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for row in records:
        if row["catalog"] == "MICCS" and row["setting"] == "cap10":
            delta = int(row["RT"]) - int(row["RE"]) - int(row["NT"]) + int(row["NE"])
            stats[int(row["stratum"])] += int(row["n"]) * np.array([delta, 1])
    values = np.array([stats[k] for k in sorted(stats)])
    assert len(values) == 17 and np.array_equal(values.sum(0), [124, 8800])
    rng = np.random.default_rng(110)
    sample = values[rng.integers(len(values), size=(DRAWS, len(values)))].sum(1)
    print("MICCS Cap-10 intent resampling range",
          np.percentile(100 * sample[:, 0] / sample[:, 1], [2.5, 97.5]))
    return [dict(stratum=k, net=net, n=n) for k, (net, n) in sorted(stats.items())]



def print_diagnostics(tables):
    # Pooling counts and averaging catalog contributions have distinct denominators.
    for setting in SETTINGS:
        def panel(name, catalog="POOL"):
            return [r for r in tables[name] if r["setting"] == setting and r["catalog"] == catalog]

        cases = panel("by_A_FT.csv")
        assert sum(r["n"] for r in cases) == 25263
        pooled = sum(r["rt_ft_fix"] - r["rt_ft_loss"] for r in cases)
        print(setting, "RT minus FT, pooled net and pp", pooled, 100 * pooled / 25263)
        for row in panel("scope.csv"):
            assert row["blocked"] + row["open"] == row["n"]
            if row["group"] in ("FT_to_RT_loss", "RT_miss_losses"):
                print(setting, row["group"], "n, blocked, open, C rescues",
                      row["n"], row["blocked"], row["open"], row["C_right"])
        for row in panel("crossings.csv"):
            assert sum(row[k] for k in ("RT_only", "IT_only", "both", "neither")) == row["n"]
            if row["reference"] != "FT":
                continue
            truth = row["A_correct"]
            miccs, = [r for r in panel("crossings.csv", "MICCS")
                      if r["reference"] == "FT" and r["A_correct"] == truth]
            cols = ["n", "RT_only", "IT_only", "both", "neither", "IT_to_RT_fix", "IT_to_RT_loss"]
            case, = [r for r in cases if r["case"] == ("A+_FT-" if truth else "A-_FT+")]
            assert [row[k] for k in ("n", "IT_to_RT_fix", "IT_to_RT_loss")] == [
                case[k] for k in ("n", "rt_it_fix", "rt_it_loss")]
            print(setting, "A_correct", truth, "FT opposite", *cols)
            print("  All catalogs", *[row[k] for k in cols])
            print("  Excluding MICCS", *[row[k] - miccs[k] for k in cols])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the six derived CSVs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python with assertions enabled.")
    raw = read("risk106/costs.csv.gz")
    links = read("groups109/links.csv")
    changes = read("angle108/changes.csv")
    stages = read("controls109/barrier.csv")
    assert len(raw) == 2 * 25263 and len(links) == 10
    def events(rows):
        return Counter((r["setting"], r["catalog"], float(r["RT_old"]), float(r["RT_new"]),
                        int(r["correct_RT"]), int(r["correct_C"])) for r in rows)
    assert events(links) == events(changes)
    tables = defaultdict(list)
    sources = {spec[0]: read(spec[0]) for spec in SOURCES}
    for setting in SETTINGS:
        counts = diagnostics(setting, raw, links, stages, tables)
        strata = {}
        for spec in SOURCES:
            paired(setting, spec, sources[spec[0]], counts, strata, tables["paired.csv"])
    tables["MICCS.csv"] = intent_sensitivity(sources["mechanisms/patterns.csv"])
    print_diagnostics(tables)
    for name, rows in tables.items():
        save_or_check(name, rows, args.write)


if __name__ == "__main__":
    main()
