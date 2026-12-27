"""Replay the offline anchored-winner comparison from anonymous numerical summaries."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 1e-10
NUMERIC = "rho G E L_out delta_I delta_R joint_gain".split()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def verify_inputs():
    expected = Counter()
    totals = Counter()
    for row in read(ROOT.parent / "decision" / "events.csv"):
        s, c, bits = row["setting"], row["catalog"], row["pattern"]
        n = int(row["count"])
        assert n > 0 and len(bits) == 13 and set(bits) <= {"0", "1"}
        totals[s] += n
        if bits[0] == "1":
            expected[s, c, bits] += n
    assert totals == {"full": 25263, "cap10": 25263}
    actual = Counter()
    groups = defaultdict(list)
    for row in read(ROOT / "open.csv"):
        s, c, bits = row["setting"], row["catalog"], row["pattern"]
        actual[s, c, bits] += 1
        active, scalar, _, cert, indep, seq, joint, best, b, tight, a_ok, same, r_ok = map(int, bits)
        b_pos, outside, picked = (int(row[k]) for k in ("b_positive", "outside", "third_in_outside"))
        assert b_pos == b and outside == 2 - b and picked in (0, 1)
        rho, g, e, length, di, dr, dj = values = [float(row[k]) for k in NUMERIC]
        assert all(map(math.isfinite, values))
        assert active and rho > TOL and g > rho + TOL and e >= 0 and length > TOL
        raw = (g + e) * (g + e) / (4 * length * length)
        assert raw <= g + TOL
        gamma = min(raw, g)
        slack = dr - gamma
        assert slack >= -TOL and -TOL <= di <= dr + TOL
        assert dr <= dj + TOL and dj <= g + TOL
        assert all(abs(x - rho) > TOL for x in (gamma, di, dr, dj))
        passes = [int(x > rho + TOL) for x in (g * g / 16, gamma, di, dr, dj)]
        assert passes == [scalar, cert, indep, seq, joint]
        assert cert <= seq <= joint <= best and indep <= seq and joint <= same
        assert not same or a_ok == r_ok
        assert tight == (abs(slack) <= TOL)
        # Empirical coincidence in this sample, not a converse to the theorem.
        assert tight == (b and picked)
        groups[s, c].append((b, picked, indep, cert, seq, joint, same, a_ok, r_ok, tight, slack))
    assert actual == expected
    assert len(groups) == 16
    return groups


def percentile(sorted_values, fraction):
    location = fraction * (len(sorted_values) - 1)
    left = int(location)
    lower = sorted_values[left]
    upper = sorted_values[math.ceil(location)]
    return lower + (location - left) * (upper - lower)


def summarize(setting, catalog, data):
    for b, picked in [(None, None), (1, None), (0, None), (1, 1), (1, 0), (0, 1), (0, 0)]:
        group = [r for r in data if (b is None or r[0] == b) and (picked is None or r[1] == picked)]
        summary = dict(setting=setting, catalog=catalog,
                       b={None: "all", 1: "kept", 0: "omitted"}[b],
                       b_positive="all" if b is None else b,
                       outside="all" if b is None else 2 - b,
                       third_in_outside="all" if picked is None else picked,
                       open=len(group))
        for j, name in enumerate("independent gamma sequential joint agree_A A_correct CES_correct equal".split(), 2):
            summary[name] = sum(r[j] for r in group)
        summary["gamma_equal"] = sum(r[3] * r[9] for r in group)
        summary["gamma_correct"] = sum(r[3] * r[7] for r in group)
        summary["gamma_without_independent"] = sum(r[3] * (1-r[2]) for r in group)
        slack = sorted(r[-1] for r in group)
        for q in (50, 90):
            summary[f"slack_p{q}"] = format(percentile(slack, q/100), ".12g") if slack else ""
        yield summary


def check_table(name, rows, write):
    path = ROOT / name
    if write:
        with path.open("w", encoding="ascii", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    assert list(read(path)) == [{k: str(v) for k, v in r.items()} for r in rows], name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate both summary tables")
    args = parser.parse_args()
    groups = verify_inputs()
    panels, pooled = [], []
    for s in ("full", "cap10"):
        data = []
        for (setting, catalog), group in sorted(groups.items()):
            if setting == s:
                panels.extend(summarize(s, catalog, group))
                data.extend(group)
        table = list(summarize(s, "pooled", data))
        pooled.extend(table)
        for row in table[:3]:
            print(s, row["b"], "certified", row["gamma"], "of", row["open"],
                  "equal", row["equal"], "agree", row["agree_A"])
    check_table("pooled.csv", pooled, args.write)
    check_table("by_catalog.csv", panels, args.write)
    print("PASS All 10,000 open decisions match the archived event counts and both summary tables.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    main()
