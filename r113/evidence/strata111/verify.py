"""Replay the paired accuracy decomposition and the endpoint checks in Table 9."""
import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from effects107 import verify as prior
from risk106 import replay as risk
import numpy as np

SETTINGS, CATALOGS = prior.SETTINGS, prior.CATALOGS
DRAWS = 10_000
EPS = 1e-10
CASES = ("11", "00", "10", "01")
GROUPS = {k: (k,) for k in CASES}
GROUPS.update(same=CASES[:2], different=CASES[2:], all=CASES)
CONTRASTS = ("RT-IT", "IT-FT", "RT-FT")
PASSES = ("RT_only", "IT_only", "both", "neither")


def split_draws(strata, raw, rng, split_rng):
    """Return signed counts by A and FT, preserving the earlier paired draws."""
    observed = Counter()
    mixed = 0
    result = {k: np.zeros((DRAWS + 1, 3), dtype=np.int64) for k in CASES}
    for label in sorted(strata):
        cells = sorted(strata[label], key=lambda x: x["pattern"])
        assert len({x["pattern"] for x in cells}) == len(cells)
        counts = np.array([int(x["count"]) for x in cells], dtype=np.int64)
        m = counts.sum()
        copies = np.empty((DRAWS + 1, len(cells)), dtype=np.int64)
        copies[0] = counts
        copies[1:] = rng.multinomial(m, counts / m, size=DRAWS) if len(cells) > 1 else m
        for j, cell in enumerate(cells):
            r, i, n, f = map(int, cell["pattern"][:4])
            size, h = int(counts[j]), int(cell["anchor_correct"])
            observed[1, r, i, n, f] += h
            observed[0, r, i, n, f] += size - h
            if r == i == f and h in (0, size):
                continue
            # Even zero-contrast mixed cells consume draws in the archived stream.
            b = copies[:, j]
            if 0 < h < size:
                mixed += 1
                good = np.empty_like(b)
                good[0] = h
                good[1:] = split_rng.binomial(b[1:], h / size)
            else:
                good = b if h else np.zeros_like(b)
            deltas = np.array([r - i, i - f, r - f])
            result["1" + str(f)] += good[:, None] * deltas
            result["0" + str(f)] += (b - good)[:, None] * deltas
    actual = Counter(zip(*(raw["correct_" + k].astype(int)
                           for k in ("A", "R", "I", "N", "FT")), strict=True))
    assert observed == actual
    for values in result.values():
        assert np.array_equal(values[:, 0] + values[:, 1], values[:, 2])
    return result, mixed


def score_counts(d):
    """Tabulate actual changes and endpoint tests independently of resampling."""
    risk.check_scores(d)
    a, r, i, f = (d["correct_" + k] for k in ("A", "R", "I", "FT"))
    margin = d["m_A"]
    assert np.all(abs(margin) > EPS) and np.array_equal(a, margin > 0)

    def passes(k):
        lower, upper = margin - d["u_" + k], margin + d["nu_" + k]
        assert np.all(abs(lower) > EPS) and np.all(abs(upper) > EPS)
        assert np.all(abs(d["m_" + k]) > EPS)
        assert np.array_equal(d["m_" + k] > 0, d["correct_" + k])
        forced = np.where(a, lower > EPS, upper < -EPS)
        assert not np.any(forced & (d["correct_" + k] != a))
        return forced

    pr, pi = passes("R"), passes("I")
    tests = (pr & ~pi, pi & ~pr, pr & pi, ~pr & ~pi)
    assert np.all(np.sum(tests, axis=0) == 1)
    stats, cells = {}, {}
    for k in CASES:
        group = (a == int(k[0])) & (f == int(k[1]))
        for name, test in zip(PASSES, tests, strict=True):
            use = group & test
            cells[k, name] = Counter(n=int(use.sum()), fix=int((use & r & ~i).sum()),
                                     loss=int((use & ~r & i).sum()))
        assert cells[k, "both"]["fix"] == cells[k, "both"]["loss"] == 0
        for name, (x, y) in zip(CONTRASTS, ((r, i), (i, f), (r, f)), strict=True):
            stats[k, name] = Counter(n=int(group.sum()), fix=int((group & x & ~y).sum()),
                                     loss=int((group & ~x & y).sum()))
        assert sum((cells[k, p] for p in PASSES), Counter()) == stats[k, "RT-IT"]
    return stats, cells


def check_earlier(s, c, stats, cells, cases, crossings):
    """Cross-check all four groups and the published two disagreement groups."""
    for k, label in zip(CASES, ("A+_FT+", "A-_FT-", "A+_FT-", "A-_FT+"), strict=True):
        old = cases[s, c, label]
        for method, prefix in (("RT-IT", "rt_it_"), ("RT-FT", "rt_ft_")):
            now = stats[k, method]
            prior.match(old, n=now["n"], **{prefix + x: now[x] for x in ("fix", "loss")})
        if k in GROUPS["different"]:
            old = crossings[s, c, "FT", k[0]]
            now = stats[k, "RT-IT"]
            changed = cells[k, "RT_only"]
            prior.match(old, n=now["n"], IT_to_RT_fix=now["fix"], IT_to_RT_loss=now["loss"],
                        RT_only_correctness_change=changed["fix"] + changed["loss"],
                        **{p: cells[k, p]["n"] for p in PASSES})


def estimates(series):
    low, high = np.percentile(series[1:], [2.5, 97.5])
    return tuple(0.0 if abs(x) < 1e-12 else float(x) for x in (series[0], low, high))


def check_intervals(s, c, samples, original):
    for j, method in ((0, "I"), (2, "FT")):
        for group, keys in (("A_correct", ("11", "10")), ("A_wrong", ("00", "01")),
                            ("all", CASES)):
            pp, lo, hi = estimates(sum(samples[k][:, j] for k in keys))
            prior.match(original[s, c, method, group], contribution_pp=pp,
                        lo95_pp=lo, hi95_pp=hi)


def combine(tables):
    return {key: sum((d[key] for d in tables), Counter()) for key in tables[0]}


def calculate():
    digest = hashlib.sha256((ROOT / "decision/strata.csv").read_bytes()).hexdigest()
    assert digest == "5f29d04b7225d4b8349c63eb21095a6dee772d9c09d4a311acc8a696bcaf6005"
    strata = prior.frequency_table()
    requests = {(s, c): d for s, c, d in risk.panels()}
    assert set(strata) == set(requests)
    cases = prior.index("frontier110/by_A_FT.csv", "setting catalog case")
    crossings = prior.index("frontier110/crossings.csv", "setting catalog reference A_correct")
    original = prior.index("effects107/contributions.csv", "setting catalog method group")
    rng = np.random.default_rng(10001)
    split_rng = np.random.default_rng([10001, 107])
    contributions, details = [], []
    mixed = 0
    for s in SETTINGS:
        points, tests, samples = [], [], []
        assert sum(len(strata[s, c]) for c in CATALOGS) == 391
        for c in (*CATALOGS, "POOL"):
            if c == "POOL":
                stats, cells = combine(points), combine(tests)
                means = {k: np.mean([d[k] for d in samples], axis=0) for k in CASES}
                check_intervals(s, "Mean8", means, original)
            else:
                raw = requests[s, c]
                n = len(raw["correct_A"])
                stats, cells = score_counts(raw)
                draws, extra = split_draws(strata[s, c], raw, rng, split_rng)
                mixed += extra
                for k in CASES:
                    for j, name in enumerate(CONTRASTS):
                        count = stats[k, name]
                        assert draws[k][0, j] == count["fix"] - count["loss"]
                series = {k: 100 * draws[k] / n for k in CASES}
                check_intervals(s, c, series, original)
                points.append(stats)
                tests.append(cells)
                samples.append(series)
            check_earlier(s, c, stats, cells, cases, crossings)
            for k in CASES:
                for p in PASSES:
                    item = cells[k, p]
                    details.append(dict(setting=s, catalog=c, group=k, endpoint=p,
                                        n=item["n"], fix=item["fix"], loss=item["loss"]))
        for group, keys in GROUPS.items():
            values = sum(means[k] for k in keys)
            np.testing.assert_allclose(values[:, 0] + values[:, 1], values[:, 2], atol=1e-12, rtol=0)
            passes = {p: sum(cells[k, p]["n"] for k in keys) for p in PASSES}
            for j, name in enumerate(CONTRASTS):
                item = sum((stats[k, name] for k in keys), Counter())
                assert sum(passes.values()) == item["n"]
                if group == "all":
                    assert item["n"] == 25263
                pp, lo, hi = estimates(values[:, j])
                contributions.append(dict(setting=s, group=group, contrast=name, n=item["n"],
                                          fix=item["fix"], loss=item["loss"], pp=pp,
                                          lo=lo, hi=hi, **passes))
    assert mixed == 19 and len(contributions) == 42 and len(details) == 288
    return {"contributions.csv": contributions, "passes.csv": details}


def save_or_check(path, rows, write):
    fields = list(rows[0])
    if write:
        with path.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == fields
        for number, (stored, expected) in enumerate(zip(reader, rows, strict=True), 2):
            assert list(stored) == fields
            for key, value in expected.items():
                if key in ("pp", "lo", "hi"):
                    ok = abs(float(stored[key]) - value) <= 1e-9
                else:
                    ok = stored[key] == str(value)
                assert ok, (path.name, number, key, stored[key], value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the two derived CSVs and check them")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    for name, rows in calculate().items():
        save_or_check(HERE / name, rows, args.write)
    print("PASS Table 9. 782 intent strata, 42 paired contributions and 288 endpoint cells.")

