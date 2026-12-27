"""Offline audit of accuracy weighting and fitting paths. Run Python with -B and assertions."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from pathlib import Path
import numpy as np

if not __debug__:
    raise SystemExit("Assertions must be enabled")
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--write", action="store_true", help="regenerate the derived CSV files")
args = cli.parse_args()
HERE = Path(__file__).resolve().parent
CAT = "BANK HWU SNIPS QIC Cure SOF MICCS ACID".split()
LONG = "BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID".split()
SHORT = dict(zip(LONG, CAT))
N = dict(zip(CAT, [3080, 1076, 224, 345, 448, 248, 8800, 11042]))
SETTINGS = ("full", "cap10")
EXTERNAL = ["SCA", "InCA", "DLNR"]
COMPS = EXTERNAL + ["BestExternal", "IT", "NT", "FT", "FW4", "Line4", "RE"]
B = 10000


def read(name):
    with (HERE.parent / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def output(name, rows):
    path = HERE / name
    if args.write:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for r, old in zip(rows, read(path), strict=True):
        assert list(r) == list(old)
        for k, v in r.items():
            if isinstance(v, (float, np.floating)):
                assert abs(float(old[k]) - v) < 1e-8, (name, k, v, old[k])
            else:
                assert old[k] == str(v), (name, k, v, old[k])
    print("PASS", name, len(rows))


def mean_pp(net, cats=CAT):
    return float(sum(Fraction(100 * int(net[c]), N[c]) for c in cats) / len(cats))


def summary(net):
    leave = {c: mean_pp(net, [d for d in CAT if d != c]) for c in CAT}
    return dict(net=sum(net.values()), equal_pp=mean_pp(net), pooled_pp=100 * sum(net.values()) / sum(N.values()),
                min7_pp=min(leave.values()), omit_min=min(leave, key=leave.get),
                max7_pp=max(leave.values()), omit_max=max(leave, key=leave.get),
                dev6_pp=mean_pp(net, CAT[:6]), last2_pp=mean_pp(net, CAT[6:]),
                MICCS_pp=mean_pp(net, ["MICCS"]), ACID_pp=mean_pp(net, ["ACID"]))


# Each source supplies its own paired outcomes. Cross-source checks compare margins only.
pairs = defaultdict(Counter)


def add(r, a, b, name):
    c = r.get("task", r.get("catalog", "ACID"))
    s = r.get("budget", r.get("setting"))
    n = int(r.get("n", r.get("count")))
    assert a in (0, 1) and b in (0, 1) and n > 0 and s in SETTINGS and SHORT.get(c, c) in CAT
    pairs[s, SHORT.get(c, c), name][a, b] += n


for r in read("parser105/outcomes.csv"):
    for name in EXTERNAL:
        add(r, int(r["RT"]), int(r[name + "_new"]), name)
for r in read("decision/strata.csv"):
    add(r, int(r["pattern"][0]), int(r["pattern"][1]), "IT")
for r in read("efficiency/paired.csv") + read("coverage/ac_fw.csv"):
    add(r, int(r["CES"]), int(r["FW4"]), "FW4")
for r in read("fourth/counts.csv"):
    add(r, int(r["MTR-CES"]), int(r["Line4"]), "Line4")
cols = [x + k for k in "TEHS" for x in "NFR"]
raw = defaultdict(Counter)
cells = defaultdict(Counter)
for r in read("interpolation/joint.csv") + read("paths/acid_paths.csv"):
    t, s, g, n = SHORT[r["task"]], r["budget"], int(r["label"]), int(r["n"])
    bits = tuple(int(r[k]) for k in cols)
    assert n > 0 and set(bits) <= {0, 1}
    raw[s, t, g][bits] += n
    for name in ("NT", "FT", "RE", "NE"):
        add(r, int(r["RT"]), int(r[name]), name)
    if (s, t) == ("cap10", "MICCS"):
        cells[r["RE"] + r["NE"]][r["RT"] + r["NT"]] += n

external = {(r["budget"], r["task"], r["vs"]): r for r in read("parser105/systems.csv")}
internal = {(r["setting"], SHORT.get(r["catalog"]), r["method"]): r for r in read("decision/pairs.csv")}
fw4 = {(r["setting"], SHORT[r["task"]]): int(r["correct"]) for r in read("matched8/panels.csv")
       if r["method"] == "FW4"}
line4 = {(r["setting"], SHORT[r["dataset"]]): int(r["correct_Line4"]) for r in read("fourth/table16.csv")
         if r["dataset"] in SHORT}
catalog, weighting, interaction, cell_rows = [], [], [], []
for s in SETTINGS:
    chosen = {}
    for t in CAT:
        def hits(m):
            p = pairs[s, t, m]
            return p[0, 1] + p[1, 1]

        best = max(EXTERNAL, key=hits)
        assert best == ("SCA" if t == "QIC" else "DLNR")
        assert sum(hits(m) == hits(best) for m in EXTERNAL) == 1
        chosen[t] = best
        pairs[s, t, "BestExternal"] = pairs[s, t, best]
    by_name = {}
    for m in COMPS + ["NE"]:
        rows = []
        for t in CAT:
            p = pairs[s, t, m]
            assert sum(p.values()) == N[t]
            fix, loss = p[1, 0], p[0, 1]
            rt, other = p[1, 1] + fix, p[1, 1] + loss
            assert rt == int(external[s, t, "SCA"]["rt"])
            if m in ("FW4", "Line4"):
                assert other == (fw4 if m == "FW4" else line4)[s, t]
            if m in EXTERNAL:
                assert (rt, other, fix, loss) == tuple(int(external[s, t, m][k]) for k in ("rt", "other", "fixes", "losses"))
            if m in ("IT", "NT", "FT"):
                old = internal[s, t, dict(IT="I", NT="N", FT="FT")[m]]
                assert (fix, loss) == (int(old["all_fix"]), int(old["all_harm"]))
            rows.append(dict(setting=s, vs=m, catalog=t, method=chosen[t] if m == "BestExternal" else m,
                             n=N[t], rt=rt, other=other, fixes=fix, losses=loss, net=fix-loss,
                             pp=100*(fix-loss)/N[t]))
        by_name[m] = {r["catalog"]: r["net"] for r in rows}
        if m == "NE":
            continue
        total = {k: sum(r[k] for r in rows) for k in ("n", "rt", "other", "fixes", "losses")}
        assert total["n"] == 25263 and total["rt"] == (22212 if s == "full" else 19057)
        for r in rows:
            r["omit_this_pp"] = mean_pp(by_name[m], [c for c in CAT if c != r["catalog"]])
        catalog.extend(rows)
        weighting.append(dict(setting=s, vs=m, **total, **summary(by_name[m])))
    # RT-RE minus NT-NE, where NT-NE = (RT-NE) - (RT-NT).
    rn = {t: by_name["RE"][t] - by_name["NE"][t] + by_name["NT"][t] for t in CAT}
    interaction.append(dict(setting=s, contrast="(RT-RE)-(NT-NE)", n=sum(N.values()), **rn,
                            **summary(rn), omit_QIC_MICCS_pp=mean_pp(rn, [c for c in CAT if c not in ("QIC", "MICCS")])))

for state in ("11", "10", "01", "00"):
    p = cells[state]
    n = sum(p.values())
    edge = n * (int(state[0]) - int(state[1]))
    final = p["10"] - p["01"]
    cell_rows.append(dict(RE=int(state[0]), NE=int(state[1]), n=n, both=p["11"], RT_only=p["10"],
                          NT_only=p["01"], neither=p["00"], edge_net=edge, final_net=final,
                          interaction=final-edge, within_pp=100*(final-edge)/n,
                          contribution_pp=100*(final-edge)/N["MICCS"]))
assert [sum(r[k] for r in cell_rows) for k in ("n", "edge_net", "final_net", "interaction")] == [8800, 55, 179, 124]
assert sum(r["interaction"] for r in cell_rows) == interaction[1]["MICCS"]
output("weighting.csv", weighting)
output("catalog.csv", catalog)
output("interaction.csv", interaction)
output("miccs_cells.csv", cell_rows)

# Extend the archived T, E and H draws with a fourth stream conditional on T,E,H.
# This preserves every historical replicate for EH and HT and permits a direct ST contrast.
def sample(stratum, streams):
    draws = np.zeros((B, len(cols)), dtype=np.int64)
    branches = [defaultdict(Counter) for _ in streams]
    for z, n in stratum.items():
        for i, tree in enumerate(branches):
            tree[z[:3*i]][z[3*i:3*i+3]] += n
        for j in range(3):
            t, e, h, seq = z[j::3]
            assert t - e == (h - e) + (t - h) == (seq - e) + (t - seq)
    parent = {}
    for level, (tree, rng) in enumerate(zip(branches, streams)):
        children = {}
        for prefix in sorted(tree):
            options = sorted(tree[prefix])
            sizes = np.array([tree[prefix][k] for k in options])
            p = sizes / sizes.sum()
            if level == 0:
                counts = rng.multinomial(sizes.sum(), p, size=B)
                assert np.all(counts.sum(axis=1) == sum(stratum.values()))
            else:
                n = parent[prefix]
                counts = n[:, None] if len(options) == 1 else rng.multinomial(n, p)
                assert np.array_equal(counts.sum(axis=1), n)
            draws[:, level*3:level*3+3] += counts @ np.array(options)
            for k, amount in zip(options, counts.T):
                children[prefix + k] = amount
        parent = children
    return np.vstack([sum(n*np.array(z) for z, n in stratum.items()), draws])


step_ref = {(r["setting"], r["step"]): r for r in read("paths/table11.csv") if r["dataset"] == "Average"}
fit_ref = {(r["setting"], r["selector"]): r for r in read("fits/table9.csv") if r["dataset"] == "Average"}
fit_rows = []
for s in SETTINGS:
    streams = [np.random.default_rng(5101)] + [np.random.default_rng([5101, i]) for i in (1, 2, 3)]
    acc, mr = [], []
    pooled = Counter()
    for t in CAT:
        rates = np.zeros((B+1, len(cols)))
        labels = 0
        totals = np.zeros((B+1, len(cols)), dtype=np.int64)
        n = 0
        for key in sorted(k for k in raw if k[:2] == (s, t)):
            patterns = raw[key]
            nt = sum(patterns.values())
            m = sample(patterns, streams)
            n += nt
            totals += m
            pooled.update(patterns)
            rates += m * (100.0 / nt)
            labels += 1
        assert n == N[t]
        T, E, H, S = np.split(totals, 4, axis=1)
        assert np.array_equal(T-E, (H-E)+(T-H))
        assert np.array_equal(T-E, (S-E)+(T-S))
        assert int((T-E)[0, 2] - (T-E)[0, 0]) == interaction[SETTINGS.index(s)][t]
        acc.append(totals * (100.0/n))
        mr.append(rates / labels)
    acc, mr = (np.mean(v, axis=0) for v in (acc, mr))
    for x in "RNF":
        r = dict(setting=s, selector=x, n=sum(pooled.values()))
        for metric, samples in (("acc", acc), ("mr", mr)):
            est = {k: samples[:, cols.index(x+k)] for k in "ESHT"}
            for k in est:
                r[metric+"_"+k] = est[k][0]
                assert abs(est[k][0]-float(fit_ref[s, x][metric+"_"+k])) < 1e-8
            for step in ("EH", "HT", "ST", "ET"):
                a, b = step
                v = est[b] - est[a]
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                prefix = step if metric == "acc" else "mr_" + step
                r[prefix + "_pp"], r[prefix + "_lo"], r[prefix + "_hi"] = v[0], lo, hi
                if metric == "acc":
                    i, j = cols.index(x+a), cols.index(x+b)
                    r[step + "_fix"] = sum(n for z, n in pooled.items() if z[j] > z[i])
                    r[step + "_loss"] = sum(n for z, n in pooled.items() if z[j] < z[i])
                    if step in ("EH", "HT"):
                        ref = step_ref[s, step]
                        np.testing.assert_allclose([v[0], lo, hi], [float(ref[x+k]) for k in ("", "_lo", "_hi")],
                                                   atol=1e-8, rtol=0)
                if step == "ET":
                    np.testing.assert_allclose([v[0], lo, hi], [float(fit_ref[s, x][metric+"_"+k])
                                               for k in ("gain", "lo", "hi")], atol=1e-8, rtol=0)
        assert r["ET_fix"]-r["ET_loss"] == r["EH_fix"]-r["EH_loss"]+r["HT_fix"]-r["HT_loss"]
        fit_rows.append(r)
output("fits.csv", fit_rows)

