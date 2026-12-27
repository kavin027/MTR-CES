"""Offline matched-direction comparison. No training, search or model calls."""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "support107"
EPS = 1e-10


def read(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, mode="rt", encoding="ascii", newline="") as f:
        yield from csv.DictReader(f)


def observation(pool, geom, ref):
    # The public pools are in the same order as both earlier scalar files.
    for k in ("setting", "catalog", "pattern", "third_in_outside"):
        assert geom[k] == ref[k]
    p = list(map(int, ref["pattern"]))
    assert len(p) == 13 and p[0] == 1
    keep, correct = p[8], p[10]
    s = 2-keep
    assert s == int(ref["outside"]) and keep == int(ref["b_positive"])
    n = int(pool["N"])
    js = list(map(float, pool["J_anchor"].split()))
    delta = list(map(float, pool["delta_edge"].split()))
    ranks = [int(k)-1 for k in pool["support_ranks"].split()]
    assert len(delta) == len(js) == n >= s == len(set(ranks)) == len(ranks)
    assert 0 <= min(ranks) and max(ranks) < n
    assert all(0 <= x <= 4+EPS for x in delta)
    assert all(-EPS <= x <= 4+EPS for x in js) and js == sorted(js)
    rho = float(ref["rho"])
    assert rho > EPS
    assert abs(rho - (float(geom["D_edge"])-float(geom["D_rival"]))) < EPS
    assert abs(delta[0]-float(ref["delta_I"])) < EPS
    assert abs(max(delta)-float(ref["delta_R"])) < EPS
    # Verify both outside gains from the anonymous support geometry. Their
    # original order is by weighted length; the new order is by anchor cost.
    expected = [max(float(geom["h"+j]),0.)**2 / float(geom["L"+j])
                for j in ("1","2")[:s]]
    observed = sorted(delta[j] for j in ranks)
    assert all(abs(a-b)<EPS for a,b in zip(sorted(expected), observed))
    assert all(abs(z-rho)>EPS for z in delta)
    hits = [int(z>rho+EPS) for z in delta]
    k = sum(hits)
    anchor = max(hits[:s])
    support = max(hits[i] for i in ranks)
    seq = int(k>0)
    assert seq == p[5] and hits[0] == p[4]
    assert p[3] <= support <= seq <= p[6] <= p[11]
    if keep:
        assert p[3] == support and anchor == p[4]
    prob = 1.-math.comb(n-k,s)/math.comb(n,s)
    assert 0 <= prob <= seq
    # Same probability computed by inclusion-exclusion at s<=2.
    check = k/n if s == 1 else 2*k/n-k*(k-1)/(n*(n-1))
    assert abs(prob-check)<1e-14
    result = dict(n=1, pool=n, tests=s, pass_candidates=k, A_correct=correct,
                  tie_cutoff=int(n>s and js[s-1]==js[s]))
    for key,value in (("uniform",prob),("anchor",anchor),("support",support),
                      ("gamma",p[3]),("seq",seq),("support_only",support*(1-anchor)),
                      ("anchor_only",anchor*(1-support))):
        result[key] = value
        result[key+"_right"] = value*correct
        result[key+"_wrong"] = value*(1-correct)
    return result


def compute():
    groups = defaultdict(list)
    rows = zip_longest(read(HERE/"pools.csv.gz"),read(OLD/"directions.csv"),
                       read(HERE.parent/"witness106/open.csv"))
    for i,(pool, geom, ref) in enumerate(rows,2):
        try:
            assert pool and geom and ref
            obs = observation(pool,geom,ref)
        except AssertionError as err:
            raise AssertionError("pool line "+str(i)) from err
        for task in (ref["catalog"],"pooled"):
            for part in ("all","keep" if int(ref["b_positive"]) else "omit"):
                groups[(ref["setting"],task,part)].append(obs)
    for file in ["by_catalog.csv","pooled.csv"]:
        for prev in read(OLD/file):
            label = {k:prev[k] for k in ("setting","catalog","stratum")}
            batch = groups.pop(tuple(label.values()))
            assert batch
            counts = {k:(math.fsum(r[k] for r in batch) if k.startswith("uniform")
                         else sum(r[k] for r in batch)) for k in batch[0]}
            for name,old in [("n","n"),("gamma","gamma"),("support","support"),
                             ("seq","sequential"),("support_right","support_correct")]:
                assert counts[name]==int(prev[old])
            assert counts["support_only"]-counts["anchor_only"]==counts["support"]-counts["anchor"]
            yield {**label,**{k:(format(v,".8f") if k.startswith("uniform") else str(v))
                              for k,v in counts.items()}}
    assert not groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    out = list(compute())
    assert len(out)==54
    for pooled,f in [(False,"by_catalog.csv"),(True,"pooled.csv")]:
        rows = [r for r in out if (r["catalog"]=="pooled")==pooled]
        if args.write:
            with (HERE/f).open("w",encoding="ascii",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        assert rows==list(read(HERE/f))
        if pooled:
            for row in rows:
                print(row["setting"], row["stratum"], "n",row["n"],"uniform",row["uniform"],
                      "anchor",row["anchor"],"support",row["support"],"seq",row["seq"])
    print("PASS: matched direction counts on 10,000 open positions, 16 panels and 54 groups.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    main()
