"""Check Cap-10 pools with the Full panel bootstrap and dataset ordering."""
from pathlib import Path
from collections import Counter, defaultdict
import sys, csv
import numpy as np

D=Path(__file__).resolve().parent
assert __debug__
T=['BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS','ACID']
sizes=dict(zip(T,[3080,1076,224,345,448,248,8800,11042]))
intents=dict(zip(T,[77,64,7,11,28,21,17,175]))
keys=['3','4','6','10']
def read(rel):
    with (D/rel).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def emit(name,rows):
    if '--write' in sys.argv:
        with (D/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    stored=read(name)
    assert len(rows)==len(stored)
    for a,b in zip(stored,rows):
        assert a.keys()==b.keys()
        for k,v in b.items():
            if isinstance(v,str):assert a[k]==v,(name,k,v)
            else:assert abs(float(a[k])-v)<1e-8,(name,k,v,a[k])
def patterns(rs,names):
    cells=Counter()
    for r in rs:
        vals=tuple(int(r[k]) for k in names)
        assert all(v in (0,1) for v in vals)
        cells[(r['task'],int(r['stratum']),vals)]+=int(r['n'])
    return cells

def bootstrap(cells):
    # Resample within each (dataset, reference intent). In each draw compute
    # rates within datasets before taking an arithmetic mean across datasets.
    g=defaultdict(Counter)
    for (t,h,v),n in cells.items():
        assert n>0
        g[t,h][v]+=n
    rng=np.random.default_rng(5101)
    acc=[]; mr=[]
    for t in T:
        reps=[]; n=0
        for k in sorted(k for k in g if k[0]==t):
            dec=sorted(g[k])
            w=np.array([g[k][c] for c in dec])
            m=w.sum(); n+=m
            draws=rng.multinomial(m,w/m,size=10000)@np.array(dec,dtype=np.int64)
            reps.append((m,draws))
        assert n==sizes[t]
        acc.append(sum(v for m,v in reps)*(100./n))
        mr.append(np.mean([v*(100./m) for m,v in reps],axis=0))
    return np.mean(acc,axis=0),np.mean(mr,axis=0)
def ci(a):
    return tuple(float(x) for x in np.percentile(a,[2.5,97.5]))
def rates(cells):
    data=defaultdict(list)
    for (t,h,v),n in cells.items():
        data[t,h].append([n,*[n*x for x in v]])
    totals={k:np.sum(v,axis=0) for k,v in data.items()}
    A=[]; M=[]
    for t in T:
        a=np.stack([v for k,v in totals.items() if k[0]==t])
        assert a[:,0].sum()==sizes[t]
        A.append(100*a[:,1:].sum(axis=0)/sizes[t])
        M.append(100*np.mean(a[:,1:]/a[:,0:1],axis=0))
    return np.mean(A,axis=0),np.mean(M,axis=0)

names='NE NT RE RT ST FE FT'.split()
raw=read('patterns.csv')
audit={(r['task'],r['K']):r for r in read('audit.csv')}
assert len(audit)==32 and {r['K'] for r in raw}==set(keys)
base=[r for r in read('../selection/patterns.csv') if r['setting']=='cap10']
near=patterns(base,['Near3'])
original=patterns(base,['Near3','FT','CES'])
support={r['task']:r for r in read('../shuffle/checks.csv')+read('../selection/acid_shuffle/acid_checks.csv')
         if r['budget']=='cap10'}
table6={r['task']:r for r in read('../selection/table6.csv') if r['setting']=='cap10'}
interval=next(r for r in read('../selection/paired6.csv')
              if (r['setting'],r['metric'],r['reference'])==('cap10','acc','FT'))
rows=[]; individual=[]
for k in keys:
    subset=[r for r in raw if r['K']==k]
    assert patterns(subset,['NT'])==near
    cells=patterns(subset,names)
    score,mr=rates(cells)
    refit=patterns(subset,['NT','FT','RT'])
    if k=='3':
        assert all(r['NT']==r['RT']==r['ST']==r['FT'] and r['different']=='0' for r in subset)
        assert all(r['NE']==r['FE']==r['RE'] for r in subset)
    if k=='10':
        assert refit==original
        archive=read('../interpolation/joint.csv')+read('../paths/acid_paths.csv')
        archived=[dict(r,stratum=r['label']) for r in archive if r['budget']=='cap10']
        six='NE NT FE FT RE RT'.split()
        assert patterns(subset,six)==patterns(archived,six)
    for t in T:
        a=audit[t,k]
        assert sizes[t]==int(a['n']) and intents[t]==int(a['intents'])
        assert sum(int(a[m]) for m in ['one','two','three'])==int(a['comparisons'])==sizes[t]*intents[t]
        assert int(a['one'])+int(a['two'])==int(a['skipped'])+int(a['repeat'])
        if k=='10':
            assert int(a['covered'])==intents[t]
            assert [a[m] for m in ('one','two','skipped','repeat')]==[support[t][m] for m in ('one','two','incomplete','repeat')]
        sub=[r for r in subset if r['task']==t]
        assert all(int(r['n'])>0 and r['different'] in ('0','1') for r in sub)
        assert all(r['different']=='1' or r['RT']==r['FT'] for r in sub)
        n=sum(int(r['n']) for r in sub)
        assert n==sizes[t]
        hits={m:sum(int(r['n'])*int(r[m]) for r in sub) for m in names}
        fix=sum(int(r['n']) for r in sub if r['RT']>r['FT'])
        loss=sum(int(r['n']) for r in sub if r['RT']<r['FT'])
        assert fix-loss==hits['RT']-hits['FT']
        individual.append(dict(task=t,K=k,n=n,**hits,fix=fix,loss=loss))
        if k=='10':
            for m,ref in zip(('NT','FT','RT'),('Near3','FT','CES')):
                assert abs(100*hits[m]/n-float(table6[t][ref+'_acc']))<1.e-10
    A,_=bootstrap(refit)
    lo,hi=ci(A[:,2]-A[:,1]);d=score[3]-score[6]
    if k=='10':
        np.testing.assert_allclose([d,lo,hi],[float(interval[z]) for z in ('delta','lo','hi')],atol=1.e-10,rtol=0.)
        for m,ref in zip((1,6,3),('Near3','FT','CES')):
            for metric,vals in [('acc',score),('mr',mr)]:
                assert abs(vals[m]-float(table6['Mean'][ref+'_'+metric]))<1.e-10
    rows.append(dict(K=k,**dict(zip(names,score)),RT_minus_FT=d,lo=lo,hi=hi,
                     **{'MR_'+m:v for m,v in zip(names,mr)}))
    print(k,*(f'{v:.2f}' for v in score[[5,2,1,4,6,3]]),f'{d:+.5f} [{lo:.2f},{hi:.2f}]')
emit('table8.csv',rows)
emit('by_catalog.csv',individual)
print('PASS Cap-10, all 32 widths by dataset, K=3 Near3 and K=10 unrestricted table and interval.')
