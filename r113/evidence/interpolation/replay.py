"""Recompute Section 5.3 and the matched full-pool comparisons using aggregate counts."""
import csv
from collections import defaultdict, Counter
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise SystemExit("Run without -O")
here = Path(__file__).resolve().parent
def data(file):
    with (here / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(file, values):
    if "--write" in sys.argv:
        with (here / file).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(values[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(values)
    old = data(file)
    assert len(old) == len(values)
    for u,v in zip(old,values):
        assert u.keys()==v.keys()
        for k,val in v.items():
            if isinstance(val,str):
                assert u[k]==val
            else:
                assert abs(float(u[k])-val)<1e-8, (file,k,u[k],val)

rows = data("joint.csv")
keys = [x+y for x in "NFR" for y in "ESHT"]
nine = [k for k in keys if k[1]!="H"]
for r in rows:
    for k in keys+["n","label"]:
        r[k]=int(r[k])
    assert all(r[k] in (0,1) for k in keys) and r["n"]>0
def match(rs, key):
    c=Counter()
    for r in rs:
        c[(r["task"],int(r[key]),*(int(r[k]) for k in ("NE","NT","FE","FT","RE","RT")))]+=int(r["n"])
    return c
a=match((r for r in rows if r["budget"]=="full"),"label")
b=match((r for r in data("../pools/patterns.csv") if r["K"]=="all"),"stratum")
assert len(a)==910 and a==b
print("PASS All 910 joint patterns shared with the unrestricted pool.")
def groups(rs):
    out=defaultdict(list)
    for r in rs: out[(r["task"],r["label"])].append(r)
    return [out[k] for k in sorted(out)]
def counts(rs,func):
    return sum(r["n"]*func(r) for r in rs)
def pair(rs,y,x):
    return counts(rs,lambda u:u[y]*(1-u[x])),counts(rs,lambda u:u[x]*(1-u[y]))
def interval(z,n):
    low,high=np.percentile(z*100/n,[2.5,97.5])
    return float(low),float(high)
def boot(rs,rng,reduce):
    # A multinomial draw of joint patterns preserves method pairing within each intent.
    ks=nine if reduce else keys
    out=np.zeros((10000,len(ks)),dtype=np.int64)
    for g in groups(rs):
        if reduce:
            co=Counter()
            for r in g: co[tuple(r[k] for k in ks)]+=r["n"]
            val=sorted(co)
            p=np.array([co[x] for x in val])
        else:
            val=[[r[k] for k in ks] for r in g]
            p=np.array([r["n"] for r in g])
        out+=rng.multinomial(p.sum(),p/p.sum(),size=len(out))@np.array(val,dtype=np.int64)
    return dict(zip(ks,out.T))
rng=np.random.default_rng(20261221)
archives={}
tasks=["BANKING77","Curekart","HWU64","QIC","SNIPS","SOFMattress","MICCS"]
for t in tasks:
    for setting in ("full","cap10"):
        archives[t,setting]=boot([r for r in rows if (r["task"],r["budget"])==(t,setting)],rng,True)
for setting in ("full","cap10"):
    archives["Six",setting]={k:sum(archives[t,setting][k] for t in tasks[:-1]) for k in nine}
original={(r["task"],r["budget"],r["contrast"]):r for r in data("prior_primary.csv")}
nested={(r["task"],r["budget"],r["contrast"]):r for r in data("../prior_intervals.csv")}
full={(r["panel"],r["contrast"]):r for r in data("../pools/intervals.csv") if r["setting"]=="all"}
ref={(r["task"],r["budget"],r["method"]):r for r in data("reference.csv")}
order={(r["panel"],r["budget"]):r for r in data("order.csv")}
result12,result13,result14=[],[],[]
for panel in ("MICCS","Six"):
    for setting in ("cap10","full"):
        pre=dict(panel=panel,setting=setting)
        rs=[r for r in rows if r["budget"]==setting and (r["task"]=="MICCS")== (panel=="MICCS")]
        n=counts(rs,lambda r:1)
        assert n==(8800 if panel=="MICCS" else 5421)
        ct={k:counts(rs,lambda u:u[k]) for k in keys}
        B=archives[panel,setting]
        U=boot(rs,np.random.default_rng(4602),False)
        for x in "NRF":
            f,l=pair(rs,x+"T",x+"E")
            t=ref[panel,setting,x]
            assert all(int(t[k])==ct[x+k] for k in 'ESHT')
            assert f-l==ct[x+"T"]-ct[x+"E"]
            if panel=="MICCS" and setting=="cap10":
                # Each reference intent has equal weight in macro recall.
                gs=groups(rs)
                assert len(gs)==17
                mr={s:100*float(np.mean([counts(g,lambda u:u[x+s])/sum(u["n"] for u in g)
                                        for g in gs])) for s in "ESHT"}
                lo,hi=interval(B[x+"T"]-B[x+"E"],n)
                result12.append(dict(**pre,selector=x,n=n,**{s:ct[x+s] for s in "ESHT"},
                                     **{"MR_"+s:mr[s] for s in "ESHT"},fix=f,loss=l,net=f-l,
                                     pp=100*(f-l)/n,lo=lo,hi=hi,mr_gain_pp=mr["T"]-mr["E"]))
        pairs=["RN","FN","RF"] if panel=="MICCS" and setting=="cap10" else ["RN","RF"]
        for comp in pairs:
            x,y=comp
            f,l=pair(rs,x+"T",y+"T")
            e=ct[x+"E"]-ct[y+"E"]
            t=ct[x+"T"]-ct[y+"T"]
            assert f-l==t
            if comp=="RN":
                v,w=original[panel,setting,"RT-NT"],original[panel,setting,"IT"]
                assert int(v["net"])==t and int(w["net"])==t-e
                low,high=float(v["lo"]),float(v["hi"])
                il,iu=float(w["lo"]),float(w["hi"])
                src="original"
            elif comp=="RF" and setting=="full":
                v,w=full[panel,"RT-FT"],full[panel,"I(R,F)"]
                assert (int(v["net"]),int(w["net"]),int(v["positive_units"]),int(v["negative_units"]))==(t,t-e,f,l)
                low,high=float(v["lo"]),float(v["hi"])
                il,iu=float(w["lo"]),float(w["hi"])
                src="pools"
            else:
                draws=B[x+"T"]-B[y+"T"]
                low,high=interval(draws,n)
                il,iu=interval(draws-B[x+"E"]+B[y+"E"],n)
                src="nine"
                if comp=="FN":
                    w=data("fn.csv")[0]
                    il,iu=float(w["low"]),float(w["high"])
                    assert abs(100*(t-e)/n-float(w["mean"]))<1e-8
                    src="nine+registered-draw"
            result13.append(dict(**pre,pair=comp,n=n,fix=f,loss=l,edges=e,interaction=t-e,filled=t,
                                 pp=100*t/n,lo=low,hi=high,i_pp=100*(t-e)/n,i_lo=il,i_hi=iu,source=src))
        for x in "FR":
            assert all(row[x+"S"] == row[x+"H"] for row in rs)
        increments=[]
        for step in ("ES","ST","EH","HT"):
            x,y=step
            dif={m:ct[m+y]-ct[m+x] for m in "NFR"}
            # Keep both paths on exactly the same paired draws, including the sequential outcome.
            draws=U
            d={m:draws[m+y]-draws[m+x] for m in "NFR"}
            delta=dif['R']-dif['N']
            increments.append(delta)
            f,l=pair(rs,"R"+y,"R"+x)
            assert dif["R"]==f-l
            rl,ru=interval(d['R'],n)
            lo,hi=interval(d['R']-d['N'],n)
            if "H" in step:
                v=nested[panel,setting,x+"-"+y]
                assert delta==int(v['units'])
                assert abs(float(v['lo_pp'])-lo)<1e-8 and abs(float(v['hi_pp'])-hi)<1e-8
            result14.append(dict(**pre,step=step,n=n,**dif,fix_R=f,loss_R=l,
                                 pp_R=100*dif["R"]/n,lo_R=rl,hi_R=ru,
                                 excess=delta,pp=100*delta/n,lo=lo,hi=hi))
        swap=order[panel,setting]
        assert increments[2:]==[int(swap['base']),int(swap['joint'])]
        assert sum(increments[:2])==sum(increments[2:])==ct['RT']-ct['RE']-ct['NT']+ct['NE']==int(swap["swap"])+int(swap["after"])
# Validate the two MICCS MR contrasts against the original archived intervals.
m={r['selector']:r for r in result12}
for contrast,estimate in [('IT',m['R']['mr_gain_pp']-m['N']['mr_gain_pp']),
                          ('RT-NT',m['R']['MR_T']-m['N']['MR_T'])]:
    archived=original['MICCS','cap10',contrast]
    assert abs(estimate-float(archived['mr']))<1e-8
    assert float(archived['ml'])<=estimate<=float(archived['mh'])
print("PASS Table 9 accuracy, all 12 macro recalls and paired gains.")
save('table12.csv',result12)
save('table13.csv',result13)
save('table14.csv',result14)
ties=[r for r in data("tied_choices.csv") if r["panel"]=="MICCS" and r["budget"]=="cap10"]
assert len(ties)==5
yy=next(int(r['correct']) for r in ties if r["rule"]=="Y")
for r in ties:
    assert int(r["edge"])==(4266 if r["rule"]=="RT" else 4275)
    assert int(r["correct"])==int(r["edge"])+int(r["fix"])-int(r["loss"])
    assert yy-int(r["correct"])==int(r["Yfix"])-int(r["Yloss"])
print("PASS Historical MICCS example, archived subgroup contrasts and historical tie counts.")
