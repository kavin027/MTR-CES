"""Replay the joint decomposition and the paired FW4 comparisons from public data."""
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from matched8 import replay as timing
from risk106 import replay as risk

SETTINGS, CATALOGS = timing.SETTINGS, timing.TASKS
OTHERS = ("FT", "N", "I")
GROUPS = ("A_correct", "A_wrong", "all")
AGREE = ("both", "R_only", "X_only", "neither")
NBOOT = 10000


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(name, columns):
    data = {}
    for row in read(name):
        key = tuple(row[c] for c in columns.split())
        assert key not in data
        data[key] = row
    return data


def match(row, **numbers):
    for field, value in numbers.items():
        assert abs(float(row[field]) - value) < 1e-9, (row, field, value)


def frozen():
    # risk.panels() separately verifies the digest of the request-level data.
    for name, digest in (
        ("decision/strata.csv", "5f29d04b7225d4b8349c63eb21095a6dee772d9c09d4a311acc8a696bcaf6005"),
        ("efficiency/paired.csv", "ce694d8ee16993fc185a20aa161fe5acf1655d84b1c7085dace9c295f309165f"),
        ("coverage/ac_fw.csv", "7acc8a3a75ba2f9de0c10409127de20a421eb978d19ab76084e646d2157e0d8c"),
        ("efficiency/timing.csv.gz", "807623d74780cefd0323387ef02b87060fc3b238be751dd8b4d2d57c0034df58"),
        ("matched8/acid_ns.csv", "fdb15181d3cea691c5c41a0d42ba722077133ca3a175f8a32877a502f478a670"),
    ):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def frequency_table():
    # Five joint correctness flags in the archived timing comparison's order.
    fw = defaultdict(lambda: defaultdict(Counter))
    for source in ("efficiency/paired.csv", "coverage/ac_fw.csv"):
        for r in read(source):
            key = r["setting"], r.get("task", "ACID")
            label = int(r.get("stratum", r.get("label")))
            fw[key][label]["".join(r[m] for m in timing.METHODS)] += int(r["n"])
    data = defaultdict(lambda: defaultdict(list))
    for r in read("decision/strata.csv"):
        data[r["setting"], r["catalog"]][int(r["stratum"])].append(r)
    assert set(data) == set(fw) == {(s, c) for s in SETTINGS for c in CATALOGS}
    assert sum(map(len, data.values())) == 782
    for key in data:
        # Strata are dense ranks of the represented reference intents.
        assert sorted(data[key]) == list(range(1, len(fw[key]) + 1))
        for i, label in enumerate(sorted(fw[key]), 1):
            decoded = Counter()
            for r in data[key][i]:
                p = r["pattern"]
                assert len(p) == 15 and set(p) <= {"0", "1"}
                assert 0 <= int(r["anchor_correct"]) <= int(r["count"]) > 0
                decoded["".join(p[j] for j in (2, 4, 3, 0, 9))] += int(r["count"])
            assert decoded == fw[key][label], (key, i)
    return data


def decompose(data, method, group_names, masks):
    r, x = data["correct_R"], data["correct_" + method]
    assert np.all(np.sum(masks, axis=0) == 1)
    for name, mask in zip(group_names, masks, strict=True):
        n = int(mask.sum())
        fix, harm, both, wrong = [
            int((mask & outcome).sum()) for outcome in (r & ~x, ~r & x, r & x, ~r & ~x)
        ]
        assert n == fix + harm + both + wrong
        yield dict(method=method, group=name, total=len(r), n=n, fix=fix, harm=harm,
                   both_correct=both, both_wrong=wrong, net=fix-harm,
                   contribution_pp=100 * (fix-harm) / len(r))


def request_rows(data):
    risk.check_scores(data)
    a, r, same_r = (data[key] for key in ("correct_A", "correct_R", "sameA_R"))
    groups, agreements = [], []
    for method in OTHERS:
        x, same_x = data["correct_" + method], data["sameA_" + method]
        assert not np.any((same_x ^ same_r) & data["sameR_" + method])
        assert not np.any(same_r & same_x & ~data["sameR_" + method])
        assert np.all(r[a] == same_r[a]) and np.all(x[a] == same_x[a])
        split = list(decompose(data, method, GROUPS[:2], (a, ~a)))
        total = next(decompose(data, method, ["all"], [np.ones_like(a)]))
        groups.extend(split + [total])
        masks = (same_r & same_x, same_r & ~same_x, ~same_r & same_x, ~same_r & ~same_x)
        by_agreement = list(decompose(data, method, AGREE, masks))
        agreements.extend(by_agreement)
        for rows in (split, by_agreement):
            for k in ("n", "fix", "harm", "both_correct", "both_wrong", "net", "contribution_pp"):
                match(total, **{k: sum(v[k] for v in rows)})
    return groups, agreements


def resample(strata, data, rng, split_rng):
    # Order R, FT, N, I, FW4. Recover Table 5's joint draws before splitting on A.
    full_joint, request_joint = Counter(), Counter()
    n = len(data["correct_A"])
    for flags in zip(*(data["correct_" + m] for m in ("A", "R", *OTHERS)), strict=True):
        request_joint[tuple(map(int, flags))] += 1
    # First row is the observed sample, subsequent rows are bootstrap replicates.
    totals = np.zeros((NBOOT + 1, 5), dtype=np.int64)
    recalls = np.zeros((NBOOT + 1, 2))
    valid = np.zeros((NBOOT + 1, 3), dtype=np.int64)
    fw4_fix = fw4_harm = 0
    for k in sorted(strata):
        rows = sorted(strata[k], key=lambda r: r["pattern"])
        assert len({r["pattern"] for r in rows}) == len(rows)
        counts = np.array([int(r["count"]) for r in rows], dtype=np.int64)
        hits = np.array([int(r["anchor_correct"]) for r in rows], dtype=np.int64)
        flags = np.array([[int(r["pattern"][j]) for j in (0, 3, 2, 1, 9)] for r in rows])
        m = counts.sum()
        draws = np.empty((NBOOT + 1, len(rows)), dtype=np.int64)
        draws[0] = counts
        draws[1:] = rng.multinomial(m, counts / m, size=NBOOT) if len(rows) > 1 else m
        draws_a = draws.copy()
        for j, (v, h, b) in enumerate(zip(counts, hits, flags, strict=True)):
            full_joint[(1, *b[:4])] += h
            full_joint[(0, *b[:4])] += v-h
            if h == 0:
                draws_a[:, j] = 0
            elif h < v:
                draws_a[0, j] = h
                draws_a[1:, j] = split_rng.binomial(draws[1:, j], h / v)
        correct = draws @ flags
        totals += correct
        recalls += correct[:, [0, 4]] / m
        valid += draws_a @ (flags[:, :1] - flags[:, 1:4])
        fw4_fix += counts @ (flags[:, 0] > flags[:, 4])
        fw4_harm += counts @ (flags[:, 0] < flags[:, 4])
    assert full_joint == request_joint and sum(full_joint.values()) == n
    # Use integer counts for both parts, including in every replicate.
    scores = 100 * np.stack((totals[:, [0, 4]] / n, recalls / len(strata)), axis=1)
    net = totals[:, :1] - totals[:, 1:4]
    parts = 100 * np.stack([valid, net - valid, net], axis=2) / n
    assert totals[0, 0] - totals[0, 4] == fw4_fix - fw4_harm
    return parts, scores, (fw4_fix, fw4_harm)


def aggregate(rows_by_catalog):
    result = []
    for rows in zip(*rows_by_catalog, strict=True):
        keys = ("method", "group")
        assert all((r["method"], r["group"]) == (rows[0]["method"], rows[0]["group"]) for r in rows)
        merged = {k: rows[0][k] for k in keys}
        for k in ("total", "n", "fix", "harm", "both_correct", "both_wrong", "net"):
            merged[k] = sum(r[k] for r in rows)
        assert merged["total"] == 25263
        merged["contribution_pp"] = np.mean([r["contribution_pp"] for r in rows])
        result.append(merged)
    return result


def interval(replicates):
    bounds = np.percentile(replicates, [2.5, 97.5])
    low, high = np.where(abs(bounds) < 1e-12, 0.0, bounds)
    return dict(lo95=low, hi95=high)


def report_fw4(setting, catalog, scores, samples):
    for j, metric in enumerate(("acc_pp", "mr_pp", "cached_ms", "raw_ms")):
        r, f = scores[j]
        yield dict(setting=setting, catalog=catalog, metric=metric, r_value=r, fw4_value=f,
                   delta=r-f, **interval(samples[j]))


def time_draws(ms, indices):
    # Both methods and both input modes use the same position sample.
    return np.array([np.percentile(ms[indices, j, 0], 95, axis=1) -
                     np.percentile(ms[indices, j, 1], 95, axis=1) for j in range(2)])


def main(write):
    frozen()
    strata = frequency_table()
    requests = {(s, c): d for s, c, d in risk.panels()}
    assert set(strata) == set(requests)
    pairs = index("decision/pairs.csv", "setting catalog method")
    risk_pairs = index("risk106/transitions.csv", "setting catalog method band")
    panels = index("matched8/panels.csv", "setting task method")
    prior = index("matched8/paired_times.csv", "setting task mode vs")
    timing_mean = index("matched8/table11.csv", "setting method")
    weighting = index("robust106/weighting.csv", "setting vs")
    durations = timing.durations()
    historical = np.random.default_rng(2117).integers(0, 128, size=(5000, 128))
    time_rng = np.random.default_rng([2117, 107])
    rng, split_rng = np.random.default_rng(10001), np.random.default_rng([10001, 107])
    contributions, agreement, fw4 = [], [], []

    for s in SETTINGS:
        parts, points, joint_samples, by_a, by_agreement, paired_counts = [], [], [], [], [], []
        for c in (*CATALOGS, "Mean8"):
            if c != "Mean8":
                d = requests[s, c]
                rows, agreements = request_rows(d)
                draws, quality, counts = resample(strata[s, c], d, rng, split_rng)
                by_a.append(rows)
                by_agreement.append(agreements)
                paired_counts.append(counts)
                parts.append(draws)
                chosen = [timing.CES, timing.METHODS.index("FW4")]
                ms = np.median(durations[c, s] / 1e6, axis=1)[:, chosen].transpose(0, 2, 1)
                point = np.vstack((quality[0], np.percentile(ms, 95, axis=0)))
                points.append(point)
                for j, method in enumerate(("CES", "FW4")):
                    match(panels[s, c, method], n=len(d["correct_A"]), acc=point[0, j],
                          mr=point[1, j], search=point[2, j], text=point[3, j])
                q = (quality[1:, :, 0] - quality[1:, :, 1]).T
                samples = [*q, *time_draws(ms, historical)]
                for j, mode in enumerate(timing.MODES):
                    ci = interval(samples[j+2])
                    match(prior[s, c, mode, "FW4"], ms=point[j+2, 0]-point[j+2, 1],
                          lo=ci["lo95"], hi=ci["hi95"])
                # The earlier per-panel checks restart seed 2117. Use independent
                # position draws across catalogs for the new equal-catalog interval.
                new_indices = time_rng.integers(0, 128, size=(5000, 128))
                joint_samples.append([*q, *time_draws(ms, new_indices)])
            else:
                rows, agreements = aggregate(by_a), aggregate(by_agreement)
                draws = np.mean(parts, axis=0)
                point = np.mean(points, axis=0)
                samples = [np.mean(x, axis=0) for x in zip(*joint_samples, strict=True)]
                for j, method in enumerate(("CES", "FW4")):
                    match(timing_mean[s, method], acc=point[0, j], mr=point[1, j],
                          search_ms=point[2, j], raw_ms=point[3, j])
                fix, harm = np.sum(paired_counts, axis=0)
                match(weighting[s, "FW4"], fixes=fix, losses=harm, equal_pp=point[0, 0]-point[0, 1])
            fw4.extend(report_fw4(s, c, point, samples))
            agreement.extend(dict(setting=s, catalog=c, **row) for row in agreements)
            np.testing.assert_allclose(draws[:, :, 0] + draws[:, :, 1], draws[:, :, 2], atol=1e-10, rtol=0)
            for row in rows:
                method, group = row["method"], row["group"]
                series = draws[:, OTHERS.index(method), GROUPS.index(group)]
                match(row, contribution_pp=series[0])
                lo, hi = np.percentile(series[1:], [2.5, 97.5])
                if group == "all":
                    match(risk_pairs[s, c, method, "all"], n=row["total"], fix=row["fix"],
                          harm=row["harm"], delta_pp=series[0])
                    match(pairs[s, c, method], n=row["total"], all_fix=row["fix"], all_harm=row["harm"],
                          all_net=row["net"], all_pp=series[0], acc_lo=lo, acc_hi=hi)
                contributions.append(dict(setting=s, catalog=c, **row, lo95_pp=lo, hi95_pp=hi))
    for name, rows, size in (("contributions", contributions, 162),
                             ("agreement", agreement, 216), ("fw4", fw4, 72)):
        assert len(rows) == size
        path = HERE / (name + ".csv")
        if write:
            with path.open("w", newline="", encoding="utf-8") as f:
                output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                output.writeheader()
                output.writerows(rows)
        for observed, expected in zip(read(path), rows, strict=True):
            assert list(observed) == list(expected)
            for field, value in expected.items():
                if isinstance(value, (int, str)):
                    assert observed[field] == str(value), (name, field, value)
                else:
                    match(observed, **{field: value})
    print("PASS Joint contributions and FW4. 16 panels, 782 intent strata and 32 paired P95 checks.")


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("Run python -B effects107/verify.py [--write] with assertions enabled.")
    main("--write" in sys.argv)
