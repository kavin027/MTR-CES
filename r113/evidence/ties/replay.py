"""Table 12. Fixed-pair controls. Offline verification with Python and NumPy."""
import csv, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
if not __debug__: raise SystemExit('Run without -O')
D=Path(__file__).resolve().parent
tasks='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
settings=('full','cap10')
n0=dict(zip(tasks,[3080,1076,224,345,448,248,8800,11042]))
def read(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_check(name,rows):
    if '--write' in sys.argv:
        with (D/name).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    for x,y in zip(rows,read(name),strict=True):
        assert x.keys()==y.keys()
        for k,v in x.items():
            if isinstance(v,str):assert v==y[k]
            else:assert abs(float(y[k])-v)<1e-8,(k,v,y[k])
cols='edge first last raw Y RE RT'.split()
panels=defaultdict(Counter)
marginal=Counter()
for r in read('patterns.csv'):
    task,s,g=r['task'],r['setting'],int(r['label'])
    n=int(r['n']);x=tuple(int(r[k]) for k in cols)
    assert task in tasks and s in settings and n>0 and set(x)<={0,1}
    panels[task,s,g][x]+=n
    marginal[task,s,g,*x[-2:]]+=n
check=Counter()
for r in read('../interpolation/joint.csv')+read('../paths/acid_paths.csv'):
    check[r['task'],r['budget'],int(r['label']),int(r['RE']),int(r['RT'])]+=int(r['n'])
assert marginal==check and sum(check.values())==50526
pools={(r['task'],r['setting']):r for r in read('pools.csv')}
assert len(pools)==16
for task in tasks:
    a,b=[{g:sum(v.values()) for (t,reg,g),v in panels.items() if (t,reg)==(task,s)} for s in settings]
    assert a==b and sum(a.values())==n0[task]
    for s in settings:
        r=pools[task,s]
        assert int(r['requests'])==n0[task] and int(r['intents'])*n0[task]==int(r['total'])
        assert 0<=int(r['all_tied'])<=int(r['tied'])<=int(r['multiple_candidates'])<=int(r['any_candidate'])<=int(r['total'])
assert int(pools['MICCS','cap10']['all_tied'])==132016
def counts(acc,j):
    k=5 if j==6 else 0
    def count(f):return sum(n for v,n in acc.items() if f(v))
    return dict(n=sum(acc.values()),edge=count(lambda v:v[k]),correct=count(lambda v:v[j]),
                fix=count(lambda v:v[j]>v[k]),loss=count(lambda v:v[j]<v[k]),
                Yfix=count(lambda v:v[4]>v[j]),Yloss=count(lambda v:v[4]<v[j]),
                Ynet=count(lambda v:v[4])-count(lambda v:v[j]),
                Y_on_edge_success=sum(n*v[k]*(v[4]-v[j]) for v,n in acc.items()),
                Y_on_edge_error=sum(n*(1-v[k])*(v[4]-v[j]) for v,n in acc.items()))
# Recheck all historical pooled numerators. Their intervals use the old stream.
old=read('../interpolation/tied_choices.csv')
assert len(old)==20
for row in old:
    agg=Counter()
    for (task,s,g),v in panels.items():
        if s==row['budget'] and (task=='MICCS' if row['panel']=='MICCS' else task in tasks[:6]): agg.update(v)
    for k,val in counts(agg,cols.index(row['rule'])).items():assert val==int(row[k]),(row,k,val)
def ci(v):return np.percentile(v,[2.5,97.5])
pairs=[('Y_first',4,1),('Y_last',4,2),('Y_raw',4,3),('RT_Y',6,4)]
table=[];changes=[]
def append(t,s,point,draw):
    row=dict(dataset=t,setting=s,**dict(zip(cols,point)))
    for name,j,k in pairs:
        row[name]=point[j]-point[k]
        row[name+'_lo'],row[name+'_hi']=ci(draw[:,j]-draw[:,k])
    table.append(row)
for s in settings:
    rng=np.random.default_rng(5101)
    estimates=[];samples=[]
    for task in tasks:
        joint=np.zeros((10000,len(cols)),dtype=np.int64)
        acc=Counter()
        for key in sorted(k for k in panels if k[:2]==(task,s)):
            c=panels[key];acc.update(c)
            x=sorted(c);n=np.array([c[v] for v in x])
            joint+=rng.multinomial(n.sum(),n/n.sum(),size=10000)@np.array(x)
        total=sum(v*np.array(k) for k,v in acc.items())
        for j in (1,2,3,4,6):
            row=counts(acc,j)
            assert row['correct']==row['edge']+row['fix']-row['loss']==total[j]
            assert row['Ynet']==row['Yfix']-row['Yloss']==total[4]-total[j]
            changes.append(dict(dataset=task,setting=s,rule=cols[j],**row))
        n=n0[task]
        estimates.append(total*(100./n));samples.append(joint*(100./n))
        append(task,s,estimates[-1],samples[-1])
    append('Average',s,np.mean(estimates,axis=0),np.mean(samples,axis=0))
    for key,i,j in pairs:
        assert abs(table[-1][key]-np.mean([r[key] for r in table[-9:-1]]))<1e-10
write_check('table12.csv',table)
write_check('counts.csv',changes)
print('PASS Table 12. Matched 50,526 decisions by registration setting and intent, all archived subgroups and both means.')

