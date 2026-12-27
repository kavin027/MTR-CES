"""Reconstruct crossings after the same first edge, using only the released 13-bit counts."""
from pathlib import Path
import csv
from collections import Counter

def counts():
    out = {s:Counter() for s in ("full", "cap10")}
    with Path(__file__).with_name("events.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            bits=row["pattern"]
            assert len(bits)==13 and set(bits)<=set("01")
            active,_,_,bound,independent,conditional,refit,_,_,_,_,_,_=map(int,bits)
            if not active:
                continue
            assert independent <= conditional <= refit and bound <= conditional
            k=out[row["setting"]]
            n=int(row["count"])
            for name,flag in zip(("open","independent","conditional","extra","explained","further"),
                               (1,independent,conditional,conditional-independent,bound*(1-independent),refit-conditional)):
                k[name]+=flag*n
    return out

if __name__=="__main__":
    if not __debug__: raise SystemExit("Enable assertions.")
    for key,k in counts().items():
        target={"full": (4253,3114,4054,940,833,70),"cap10": (5747,4651,5530,879,835,152)}
        assert tuple(k[name] for name in ("open","independent","conditional","extra","explained","further"))==target[key]
        print("PASS",key,dict(k))
