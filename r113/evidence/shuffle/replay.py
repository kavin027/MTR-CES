"""Recompute Table 7 and the paired CES--FW perturbation differences from anonymous aggregates."""
from pathlib import Path
from statistics import fmean
import csv, sys, io
D=Path(__file__).resolve().parent
assert __debug__
def load(f):
    with (D/f).open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))
def table(path,data):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(data[0]),lineterminator="\n")
    w.writeheader()
    for item in data:w.writerow({k:format(v,'.6f') if isinstance(v,float) else v for k,v in item.items()})
    if '--write' in sys.argv:(D/path).write_bytes(out.getvalue().encode())
    assert (D/path).read_text()==out.getvalue(),path
def qtile(x,p):
    a=sorted(x);t=(len(a)-1)*p;l=int(t)
    return a[l]+(a[l+1]-a[l])*(t-l)
checks=load("checks.csv")
assert len(checks)==14 and len(set((r['task'],r['budget']) for r in checks))==14
assert all(r['input_check']==r['donor_check']==r['prediction_check']=='match' for r in checks)
assert all(float(r['max_replay_error'])<1.e-10 for r in checks)
assert [sum(int(r[k]) for r in checks) for k in ('n','cells','one','two','incomplete','repeat')]==[28442,957478,3,447,275,175]
data=load("assignments.csv")
assert len(data)==7000
lookup={}
for r in data:
    k=(r['task'],r['budget'],r['method'],int(r['rep']))
    assert k not in lookup
    x=lookup[k]={a:(float(v) if a.endswith('MR') else int(v)) for a,v in r.items() if a not in ('task','budget','method','rep')}
    assert x['own']-x['swap']==x['fix']-x['loss']
    assert 0<=x['exposed']<=x['n'] and x['exposed']<=x['changed']<=x['eligible']<=x['cells']
    assert 0<=x['fix']+x['loss']<=x['switch']<=x['n']
print('study setting method | own swap drop | MR-own MR-swap | fixes losses | exposed %')
methods=['NT','FT','RT','pair-FT','pair-RT']
summary=[];paired=[];contrasts=[]
for study in ['Six','MICCS']:
    tasks=sorted(set(r['task'] for r in checks if (r['task']=='MICCS')==(study=='MICCS')))
    assert len(tasks)==(6 if study=='Six' else 1)
    for setting in ['full','cap10']:
        draws={}
        for method in methods:
            results=[]
            for j in range(100):
                parts=[lookup[t,setting,method,j] for t in tasks]
                total={k:sum(p[k] for p in parts) for k in parts[0]}
                n=total['n']; assert n==(5421 if study=='Six' else 8800)
                results.append(dict(ownAcc=100*total['own']/n,swappedAcc=100*total['swap']/n,
                    drop=100*(total['own']-total['swap'])/n,ownMR=total['ownMR']/len(tasks),
                    swappedMR=total['swapMR']/len(tasks),fix=total['fix'],loss=total['loss'],
                    filledWinnerTripleChangedPct=100*total['exposed']/n,
                    changedTriplePct=100*total['changed']/total['cells'],eligiblePct=100*total['eligible']/total['cells'],
                    labelChanges=total['switch']))
            assert len(set(t['ownAcc'] for t in results))==1
            draws[method]=results
            avg={k:fmean(t[k] for t in results) for k in results[0]}
            print(study,setting,method,*['%.2f'%n for n in list(avg.values())[:8]])
            summary.append(dict(task=study,budget=setting,score=method,requests=n,**avg))
        if '--legacy' in sys.argv:
            import zipfile
            with zipfile.ZipFile(sys.argv[sys.argv.index('--legacy')+1]) as z:
                old=list(csv.DictReader(io.StringIO(z.read('base/binding17/summary.csv').decode('utf-8-sig'))))
            for t in summary[-5:]:
                if t['score'] not in ('RT','pair-RT','NT'): continue
                ref=next(o for o in old if (o['task'],o['budget'],o['score'])==(study,setting,t['score']))
                for name in avg: assert abs(float(ref[name])-t[name])<5.1e-7,(study,setting,t['score'],name)
        ds=[]
        for j,(r,f) in enumerate(zip(draws['RT'],draws['FT'])):
            assert r['eligiblePct']==f['eligiblePct']
            d=dict(ownLead=r['ownAcc']-f['ownAcc'],swapLead=r['swappedAcc']-f['swappedAcc'],excessDrop=r['drop']-f['drop'])
            assert abs(d['ownLead']-d['swapLead']-d['excessDrop'])<1.e-10
            paired.append(dict(task=study,budget=setting,rep=j,**d))
            ds.append(d)
        d={k:fmean(q[k] for q in ds) for k in ds[0]}
        gaps=[q['excessDrop'] for q in ds]
        contrasts.append(dict(task=study,budget=setting,**d,assignmentQ025=qtile(gaps,.025),assignmentQ975=qtile(gaps,.975),
                            positiveAssignments=sum(x>1e-10 for x in gaps)))
table("summary.csv",summary)
table("same_donor.csv",paired)
table("contrasts.csv",contrasts)
print("PASS 14 original panels, 100 shuffles, 20 archived rows, 400 direct matched-donor contrasts.")

