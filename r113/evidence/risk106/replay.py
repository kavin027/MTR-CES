"""Verify the released score contrasts and rebuild the three risk tables."""
import csv
import gzip
import hashlib
import itertools
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = ("full", "cap10")
DATASETS = "ACID BANKING77 Curekart HWU64 MICCS QIC SNIPS SOFMattress".split()
METHODS = ("R", "I", "N", "FT")
EPS = 1e-10
TOLS = (10, 8, 6, 4)


def panels():
    with (HERE / "costs.csv.gz").open("rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert digest == "7afd63ff1e2055ca11463e805a65d0199abbd03a26c011b9bb423d07fae7dfb5"
    with gzip.open(HERE / "costs.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        keys = next(reader)
        assert keys[:2] == ["setting", "catalog"] and len(keys) == len(set(keys))
        groups = itertools.groupby(reader, key=lambda row: tuple(row[:2]))
        for (setting, catalog), rows in groups:
            values = np.array([row[2:] for row in rows], dtype=float)
            assert np.isfinite(values).all() and values.shape[1] == len(keys) - 2
            data = dict(zip(keys[2:], values.T))
            for key, v in data.items():
                if key.startswith(("correct_", "same", "switch")):
                    assert np.isin(v, [0, 1]).all()
                    data[key] = v.astype(bool)
            yield setting, catalog, data


def check_scores(d):
    m, gain = d["m_A"], d["gain_A"]
    assert gain.min() >= -EPS
    for method in (*METHODS, "A"):
        gap = d["gap_" + method]
        margin = d["m_" + method]
        ok = d["correct_" + method]
        assert (gap >= 0).all() and (gap <= abs(margin) + EPS).all()
        assert (margin[ok] >= -EPS).all() and (margin[~ok] <= EPS).all()
        close(gap[ok], margin[ok])
        if method == "A":
            continue
        u, nu = d["u_" + method], d["nu_" + method]
        w, same, switch = (d[k + "_" + method] for k in ("winner", "sameA", "switchA"))
        assert min(u.min(), nu.min(), w.min()) >= -EPS
        assert (u <= gain + EPS).all()
        close(margin, m - (u - nu))
        correct = d["correct_A"]
        close(w[correct], u[correct])
        close(w[~correct & ~switch], nu[~correct & ~switch])
        assert np.all(nu[~correct] <= w[~correct] + EPS)
        assert np.array_equal(same, (ok & correct) | (~ok & ~correct & ~switch))
        if method != "R":
            same_r = d["sameR_" + method]
            switch_r = d["switchR_" + method]
            r = d["correct_R"]
            assert np.array_equal(same_r, (r & ok) | (~r & ~ok & ~switch_r))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def count(v):
    return int(np.count_nonzero(v))


def summaries(meta, d, m, use):
    u = d["u_" + m][use]
    nu = d["nu_" + m][use]
    winner = d["winner_" + m][use]
    f = {"fit_1e%d_pct" % k: 100 * np.mean(u <= 10.0**(-k)) for k in TOLS}
    result = dict(**meta, **f, u_mean=u.mean(), u_median=np.median(u), u_p90=np.quantile(u, 0.9),
                  nu_mean=nu.mean(), winner_mean=winner.mean(), margin_mean=d["m_" + m][use].mean(),
                  rival_switch=count(d["switchA_" + m][use]), correct=count(d["correct_" + m][use]),
                  same_A=count(d["sameA_" + m][use]), tie_A=count(d["gap_A"][use] <= EPS),
                  tie_M=count(d["gap_" + m][use] <= EPS))
    for k in TOLS:
        result["fit_1e%d_n" % k] = count(u <= 10.0**(-k))
    gain = d["gain_A"][use]
    valid = gain > EPS
    frac = u[valid] / gain[valid]
    assert len(frac) and frac.min() > -EPS and frac.max() <= 1 + EPS
    scaled = dict(**meta, zero=count(gain == 0), excluded=count(~valid), included=count(valid),
                  frac_mean=frac.mean(), frac_median=np.median(frac), frac_p90=np.quantile(frac, 0.90))
    return result, scaled


def transitions(meta, d, x, use):
    same = d["sameR_" + x]
    r, other = d["correct_R"], d["correct_" + x]
    fix, harm, ww = r & ~other, ~r & other, ~same & ~r & ~other
    own = d["u_" + x] - d["u_R"]
    rival = d["nu_" + x] - d["nu_R"]
    better = own > EPS
    outpaced = better & (rival > own + EPS)
    tied = (d["gap_R"] <= EPS) | (d["gap_" + x] <= EPS)
    m = d["m_A"]
    z_r = d["u_R"] - d["nu_R"]
    z_x = d["u_" + x] - d["nu_" + x]
    strict = ~tied
    close(d["m_R"] - d["m_" + x], own - rival)
    assert np.array_equal(fix & strict, strict & (z_r < m) & (m < z_x))
    assert np.array_equal(harm & strict, strict & (z_x < m) & (m < z_r))
    assert not np.any(harm & strict & better & ~outpaced)
    assert not np.any(fix & strict & outpaced)
    assert np.all(same.astype(int) + fix + harm + ww == 1)
    # Only the true cost changes first. Keep X's minimum wrong cost fixed.
    possible = ~other & (d["m_" + x] + own > EPS)
    masks = dict(same=same, fix=fix, harm=harm, ww=ww, better=better,
                 better_same=better & same, better_fix=better & fix, better_harm=better & harm,
                 better_ww=better & ww, outpaced=outpaced, outpaced_harm=outpaced & harm,
                 outpaced_still_wrong=outpaced & ~r & ~other, own_only=possible,
                 own_only_blocked=possible & ~r, rival_switch=d["switchR_" + x],
                 rival_switch_harm=d["switchR_" + x] & harm, tie=tied, tie_A=d["gap_A"] <= EPS)
    row = dict(**meta, **{name: count(mask & use) for name, mask in masks.items()})
    for name in ("fix", "harm", "ww", "better", "better_same", "outpaced"):
        row[name + "_pct"] = 100 * row[name] / meta["n"]
    row["delta_pp"] = 100 * (row["fix"] - row["harm"]) / meta["n"]
    return row


def balanced(rows):
    for s, m, b in itertools.product(SETTINGS, METHODS, ("all", "near", "other")):
        subset = [r for r in rows if r["setting"] == s and r["method"] == m and r["band"] == b]
        if not subset:
            continue
        assert sorted(r["catalog"] for r in subset) == DATASETS
        mean = dict(setting=s, catalog="Mean8", method=m, band=b)
        for key, v in subset[0].items():
            if key not in mean:
                vals = [r[key] for r in subset]
                mean[key] = sum(vals) if isinstance(v, int) else np.mean(vals)
        rows.append(mean)


def crosscheck(dist, pairs):
    def load(path):
        with (HERE.parent / path).open(encoding="utf-8-sig", newline="") as f:
            return {(r["setting"], r["catalog"], r["method"]): r for r in csv.DictReader(f)}

    perf = load("decision/performance.csv")
    hits = load("mechanisms/precision.csv")
    contrasts = load("decision/pairs.csv")
    for data, ref, mapping in (
        (dist, perf, dict(n="n", correct="correct", u_mean="own_regret", nu_mean="rival_regret", margin_mean="margin")),
        (dist, hits, dict(fit_1e10_n="k3_count", fit_1e10_pct="k3")),
        (pairs, contrasts, dict(fix="all_fix", harm="all_harm", ww="all_ww", better="true_better",
                                better_fix="own_better_fix", better_harm="own_better_harm",
                                rival_switch_harm="rival_changed_harm", delta_pp="all_pp"))):
        for row in data:
            if row["band"] == "all":
                key = row["setting"], row["catalog"], row["method"]
                for field, old in mapping.items():
                    close(row[field], float(ref[key][old]))


def table(name, rows, write):
    path = HERE / (name + ".csv")
    if write:
        with path.open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    with path.open(encoding="utf-8", newline="") as f:
        stored = list(csv.DictReader(f))
    assert len(stored) == len(rows)
    for ref, r in zip(stored, rows):
        assert list(ref) == list(r)
        for k, value in r.items():
            if isinstance(value, (str, int)):
                assert ref[k] == str(value), (name, k, value)
            else:
                assert abs(float(ref[k]) - value) <= 1e-12, (name, k, value)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("Use python -B replay.py [--write] with assertions enabled.")
    dist, scaled, pairs, seen = [], [], [], []
    for setting, catalog, d in panels():
        seen.append((setting, catalog))
        check_scores(d)
        absolute = abs(d["m_A"])
        near = absolute <= np.quantile(absolute, 0.25, method="linear")
        for band, mask in (("all", np.ones_like(near)), ("near", near), ("other", ~near)):
            for method in METHODS:
                meta = dict(setting=setting, catalog=catalog, method=method, band=band, n=count(mask))
                raw, ratio = summaries(meta, d, method, mask)
                dist.append(raw)
                scaled.append(ratio)
                if method != "R":
                    pairs.append(transitions(meta, d, method, mask))
    assert seen == list(itertools.product(SETTINGS, DATASETS))
    for rows in (dist, scaled, pairs):
        balanced(rows)
    crosscheck(dist, pairs)
    for name, rows in (("distribution", dist), ("normalized", scaled), ("transitions", pairs)):
        table(name, rows, "--write" in sys.argv)
    print("PASS 16 score panels, 4 selectors, 3 margin bands and all original paired totals.")


if __name__ == "__main__":
    main()
