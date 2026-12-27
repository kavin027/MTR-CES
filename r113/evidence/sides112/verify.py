"""Reconstruct two cost contributions and independently check paired accuracy strata."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B, SEED, EPS = 20_000, 86111, 1e-10
CATALOGS = "ACID BANKING77 Curekart HWU64 MICCS QIC SNIPS SOFMattress".split()
METHODS = {"FT": "RT-FT", "I": "RT-IT", "N": "RT-Near3"}
CASES = ("11", "00", "10", "01")
GROUPS = {k: (k,) for k in CASES}
GROUPS.update(same=CASES[:2], different=CASES[2:], all=CASES)
PATH = ("RT-IT", "IT-FT", "RT-FT")
ORDERS = ("annotated_first", "annotated_second", "rival_first", "rival_second")
SIDES = ("annotated", "rival", "net")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load():
    costs, strata = ROOT / "risk106/costs.csv.gz", ROOT / "decision/strata.csv"
    assert hashlib.sha256(costs.read_bytes()).hexdigest() == "7afd63ff1e2055ca11463e805a65d0199abbd03a26c011b9bb423d07fae7dfb5"
    assert hashlib.sha256(strata.read_bytes()).hexdigest() == "5f29d04b7225d4b8349c63eb21095a6dee772d9c09d4a311acc8a696bcaf6005"
    panels = {}
    with gzip.open(costs, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        fields = next(rows)[2:]
        for key, part in groupby(rows, key=lambda row: tuple(row[:2])):
            arr = np.array([row[2:] for row in part], dtype=float)
            assert key not in panels and np.isfinite(arr).all()
            d = panels[key] = dict(zip(fields, arr.T, strict=True))
            for m in ("A", "R", *METHODS):
                margin = d["m_" + m]
                if m != "A":
                    u, v = d["u_" + m], d["nu_" + m]
                    assert min(u.min(), v.min()) >= -EPS
                    assert np.max(abs(d["m_A"] - u + v - margin)) < EPS
                assert np.min(abs(margin)) > EPS
                assert np.array_equal(margin > 0, d["correct_" + m])
    intents = defaultdict(lambda: defaultdict(Counter))
    for row in read("decision/strata.csv"):
        h = intents[row["setting"], row["catalog"]][row["stratum"]]
        a, n = int(row["anchor_correct"]), int(row["count"])
        assert 0 <= a <= n and n > 0
        flags = tuple(map(int, row["pattern"][:4]))
        for bit, count in ((1, a), (0, n - a)):
            if count:
                h[bit, *flags] += count
    assert set(panels) == set(intents) and len(panels) == 16
    return panels, intents


def resample(hist, rng):
    """One row of observed counts followed by B paired multinomial replicates."""
    counts = np.array(list(hist.values()), dtype=np.int64)
    n = counts.sum()
    if len(counts) == 1:
        return np.broadcast_to(counts, (B + 1, 1))
    return np.vstack((counts, rng.multinomial(n, counts / n, size=B)))


def interval(values):
    return tuple(map(float, (values[0], *np.percentile(values[1:], (2.5, 97.5)))))


def check_strata(d, strata, stats, samples, rng):
    """Compare joint frequencies, then use intent strata for actual outcomes only."""
    observed = Counter()
    scale = 100 / (len(d["m_A"]) * len(CATALOGS))
    for label in sorted(strata):
        observed.update(strata[label])
        hist = Counter()
        for (a, r, i, near, f), count in strata[label].items():
            hist[a, r, i, f] += count
        draws = resample(hist, rng)
        for amounts, (a, r, i, f) in zip(draws.T, hist, strict=True):
            case = f"{a}{f}"
            delta = np.array([r - i, i - f, r - f])
            stats[case] += amounts[0] * np.array([np.ones(3, int), delta > 0, delta < 0])
            samples[case] += amounts[:, None] * scale * delta
    actual = Counter(zip(*(d["correct_" + k] for k in ("A", "R", "I", "N", "FT")), strict=True))
    assert observed == actual


def contributions(d, x, rng):
    """Switch the annotated term and the minimum rival term in both orders."""
    def margin(l, v):
        return d["m_A"] - d["u_" + l] + d["nu_" + v]

    margins = np.array([margin(x, x), margin("R", x), margin(x, "R"), margin("R", "R")])
    minimum = float(np.min(abs(margins)))
    assert minimum > EPS
    start, ann, rival, end = (margins > 0).astype(int)
    assert np.array_equal(start, d["correct_" + x]) and np.array_equal(end, d["correct_R"])
    orders = np.array([ann - start, end - rival, rival - start, end - ann])
    left, right = (orders[0] + orders[1]) / 2, (orders[2] + orders[3]) / 2
    net = end - start
    assert np.array_equal(left + right, net)
    hist = Counter(zip(left, right, net, strict=True))
    values = resample(hist, rng) @ np.array(list(hist)) * (100 / len(net))
    result = dict(n=len(net), fix=int(np.sum(net == 1)), loss=int(np.sum(net == -1)))
    for event, sign in (("fix", 1), ("loss", -1)):
        for name, a, b in (("annotated_only", end, start), ("rival_only", start, end),
                           ("either", end, end), ("joint", start, start)):
            result[name + "_" + event] = int(np.sum((net == sign) & (ann == a) & (rival == b)))
        assert sum(v for k, v in result.items() if k.endswith("_" + event)) == result[event]
    result.update(zip(ORDERS, map(float, 100 * orders.mean(axis=1)), strict=True))
    result["min_abs_margin"] = minimum
    return result, values, np.array([left, right, net])

def summarize(setting, catalog, x, rows, values, reference):
    counts = {k: sum(row[k] for row in rows) for k, v in rows[0].items() if isinstance(v, int)}
    orders = {k: float(np.mean([row[k] for row in rows])) for k in ORDERS}
    row = dict(setting=setting, catalog=catalog, contrast=METHODS[x], **counts, **orders)
    assert np.max(abs(values[:, 0] + values[:, 1] - values[:, 2])) < EPS
    for side, column in zip(SIDES, values.T, strict=True):
        row[side + "_pp"], row[side + "_lo"], row[side + "_hi"] = interval(column)
        if side != "net":
            assert abs(2 * column[0] - orders[side + "_first"] - orders[side + "_second"]) < EPS
    row["min_abs_margin"] = min(r["min_abs_margin"] for r in rows)
    ref = reference[setting, catalog, x]
    assert (row["n"], row["fix"], row["loss"]) == tuple(int(ref[k]) for k in ("n", "all_fix", "all_harm"))
    assert abs(row["net_pp"] - float(ref["all_pp"])) < EPS
    return row


def ft_groups(setting, catalog, scores, totals, archive):
    """Count each request once. Every group uses its catalog's entire denominator."""
    rows = []
    for k in CASES:
        n = total = fix = loss = 0
        values = np.zeros(3)
        for d, parts in scores:
            mask = (d["correct_A"] == int(k[0])) & (d["correct_FT"] == int(k[1]))
            n += int(mask.sum())
            total += len(mask)
            fix += int(np.sum(parts[2, mask] > 0))
            loss += int(np.sum(parts[2, mask] < 0))
            values += 100 * parts[:, mask].sum(axis=1) / len(mask) / len(scores)
        a, r, net = map(float, values)
        assert abs(a + r - net) < EPS
        if catalog == "Mean8":
            ref = archive[setting, k, "RT-FT"]
            assert (n, fix, loss) == tuple(int(ref[t]) for t in ("n", "fix", "loss"))
            assert abs(net - float(ref["pp"])) < EPS
        rows.append(dict(setting=setting, catalog=catalog, group=k, n=n, total=total,
                         fix=fix, loss=loss, annotated_pp=a, rival_pp=r, net_pp=net))
    for key in ("n", "fix", "loss", "annotated_pp", "rival_pp", "net_pp"):
        assert abs(sum(r[key] for r in rows) - totals[key]) < EPS
    return rows


def calculate():
    panels, intents = load()
    pairs = {(r["setting"], r["catalog"], r["method"]): r for r in read("decision/pairs.csv")}
    archive = {(r["setting"], r["group"], r["contrast"]): r for r in read("strata111/contributions.csv")}
    assert len(archive) == 42
    rng = np.random.default_rng(SEED)
    sides, strata, groups = [], [], []
    for setting in ("full", "cap10"):
        assert sum(len(intents[setting, c]) for c in CATALOGS) == 391
        stats = {k: np.zeros((3, 3), dtype=np.int64) for k in CASES}
        samples = {k: np.zeros((B + 1, 3)) for k in CASES}
        rows, draws, ft = defaultdict(list), defaultdict(list), []
        for catalog in CATALOGS:
            d = panels[setting, catalog]
            check_strata(d, intents[setting, catalog], stats, samples, rng)
            for x in METHODS:
                row, values, parts = contributions(d, x, rng)
                rows[x].append(row)
                draws[x].append(values)
                sides.append(summarize(setting, catalog, x, [row], values, pairs))
                if x == "FT":
                    ft.append((d, parts))
                    groups.extend(ft_groups(setting, catalog, [ft[-1]], sides[-1], archive))
        for x in METHODS:
            means = np.mean(draws[x], axis=0)
            sides.append(summarize(setting, "Mean8", x, rows[x], means, pairs))
            if x == "FT":
                groups.extend(ft_groups(setting, "Mean8", ft, sides[-1], archive))
        for group, cases in GROUPS.items():
            counts = sum(stats[k] for k in cases)
            values = sum(samples[k] for k in cases)
            assert np.max(abs(values[:, 0] + values[:, 1] - values[:, 2])) < EPS
            for j, contrast in enumerate(PATH):
                n, fix, loss = map(int, counts[:, j])
                pp, lo, hi = interval(values[:, j])
                ref = archive[setting, group, contrast]
                assert (n, fix, loss) == tuple(int(ref[k]) for k in ("n", "fix", "loss"))
                assert abs(pp - float(ref["pp"])) < EPS
                if group == "all":
                    assert n == 25263
                strata.append(dict(setting=setting, group=group, contrast=contrast, n=n, fix=fix,
                                   loss=loss, pp=pp, lo=lo, hi=hi))
    return {"contributions.csv": sides, "strata.csv": strata, "ft_groups.csv": groups}


def verify(path, rows, write):
    if write:
        with path.open("w", encoding="ascii", newline="") as stream:
            out = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    with path.open(encoding="ascii", newline="") as stream:
        saved = csv.DictReader(stream)
        assert saved.fieldnames == list(rows[0])
        for i, (record, expected) in enumerate(zip(saved, rows, strict=True), 2):
            assert list(record) == list(expected)
            for k, v in expected.items():
                ok = abs(float(record[k]) - v) <= EPS if isinstance(v, float) else record[k] == str(v)
                assert ok, (path.name, i, k, record[k], v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace and verify all three derived tables")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    for name, table in calculate().items():
        verify(HERE / name, table, args.write)
    print(f"PASS. 54 cost decompositions, 72 FT group rows, 42 paired accuracy contributions, {B:,} draws.")
