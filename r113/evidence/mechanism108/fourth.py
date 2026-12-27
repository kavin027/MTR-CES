"""Paired stratified check of the two support-expansion paths from r107."""
import csv,sys,numpy as np
if not __debug__:raise RuntimeError('Enable assertions')
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent
names=['MTR-CES','B4','Line4','H4']
fields={}
with (base/'fourth/counts.csv').open(encoding='utf-8-sig') as f:
    for x in csv.DictReader(f):
        key=x['budget'],x['task'],x['label']
        fields.setdefault(key,[]).append([int(x[n]) for n in names+['n','n_Line4_H4_differ']])
reps=10000
rng=np.random.default_rng(10001)
final=[]
for s in ['full','cap10']:
    tasks=list(dict.fromkeys(t for b,t,l in fields if b==s))
    assert len(tasks)==8
    acc=np.zeros((reps,4))
    mr=np.zeros_like(acc)
    freq=np.zeros((4,4),int)
    total=0
    disagree=0
    points=np.zeros((2,4))
    for task in tasks:
        groups=[np.array(u) for (b,t,l),u in fields.items() if b==s and t==task]
        d=sum(a[:,4].sum() for a in groups)
        total+=d
        for a in groups:
            y=a[:,:4]
            n=a[:,4]
            disagree+=a[:,5].sum()
            z=n.sum()
            b=rng.multinomial(z,n/z,size=reps)@y
            acc+=b*(100/(8*d))
            mr+=b*(100/(8*z*len(groups)))
            points[0]+=n@y*(100/(8*d))
            points[1]+=n@y*(100/(8*z*len(groups)))
            freq+=((1-y).T*n)@y
    assert total==25263 and disagree==dict(full=45,cap10=51)[s]
    with (base/'fourth/table16.csv').open(encoding='utf-8-sig') as f:
        tbl=[r for r in csv.DictReader(f) if r['setting']==s]
    for j,method in enumerate(names):
        for i,key in enumerate(['acc_','mr_']):
            assert abs(points[i,j]-np.mean([float(r[key+method]) for r in tbl]))<1.e-9
    print(np.__version__,s,total,disagree)
    for i,j in [(0,1),(1,3),(0,2),(2,3)]:
        row=dict(setting=s,source=names[i],target=names[j],fix=freq[i,j],harm=freq[j,i])
        for h,(k,v) in enumerate([('acc',acc),('macro_recall',mr)]):
            row[k+'_pp']=points[h,j]-points[h,i]
            row[k+'_lo'],row[k+'_hi']=np.percentile(v[:,j]-v[:,i],[2.5,97.5])
        final.append(row)
        print(*[round(float(x),4) if isinstance(x,np.floating) else x for x in row.values()])
path=out/'support_comparisons.csv'
if '--write' in sys.argv:
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(final[0]))
        w.writeheader()
        w.writerows(final)
with path.open(encoding='utf-8-sig') as f:stored=list(csv.DictReader(f))
assert len(stored)==len(final)==8
for x,y in zip(stored,final):
    for k in y:
        if type(y[k])==str:assert x[k]==y[k]
        else:assert abs(float(x[k])-y[k])<1.e-9
print("PASS paired paths through B4 and Line4.")
