"""Reconstruct rates from joint correctness counts. --write regenerates the CSV."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import sys,csv

folder=Path(__file__).resolve().parent
tasks=('BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS','ACID')
n_expected=(3080,1076,224,345,448,248,8800,11042)
methods=('Near3','CES','FT','FW3')
patterns=defaultdict(list)
with (folder/'patterns.csv').open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        key=r['task'],r['setting']
        assert key[0] in tasks and key[1] in ('full','cap10')
        patterns[key].append({k:int(v) for k,v in r.items() if k not in ('task','setting')})
out=[]
for setting in ('full','cap10'):
    batch=[]
    for t,target in zip(tasks,n_expected):
        P=patterns[t,setting]
        n=sum(d['n'] for d in P)
        assert n==target and all(d['n']>0 for d in P)
        group=defaultdict(list)
        for d in P:
            assert all(d[m] in (0,1) for m in methods)
            group[d['stratum']].append(d)
        row=dict(setting=setting,task=t,n=n)
        def rate(subset,m):return 100*sum(d['n']*d[m] for d in subset)/sum(d['n'] for d in subset)
        for m in methods:
            row[m+'_acc']=rate(P,m)
            row[m+'_mr']=mean(rate(S,m) for S in group.values())
        for m in ('Near3','FT','FW3'):
            fix=sum(d['n'] for d in P if d['CES']>d[m])
            loss=sum(d['n'] for d in P if d['CES']<d[m])
            row['fix_'+m]=fix
            row['loss_'+m]=loss
            row['gain_acc_'+m]=100*(fix-loss)/n
            row['gain_mr_'+m]=row['CES_mr']-row[m+'_mr']
        batch.append(row)
    out.extend(batch)
    # Average only rates. Counts represent paired observations across datasets.
    avg=dict(setting=setting,task='Mean')
    for k in list(batch[0])[2:]:
        op=sum if k=='n' or k.startswith(('fix_','loss_')) else mean
        avg[k]=op(x[k] for x in batch)
    out.append(avg)
dest=folder/'table6.csv'
if '--write' in sys.argv:
    with dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
with dest.open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(out)
for row,old in zip(out,rows):
    assert row.keys()==old.keys()
    for k,v in row.items():
        if isinstance(v,str):assert old[k]==v
        else:assert abs(float(old[k])-v)<1e-9
print('PASS Table 6, 16 matched rosters and two equal-dataset averages.')
