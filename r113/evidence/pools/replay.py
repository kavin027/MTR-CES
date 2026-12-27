"""Replay from count patterns only. No text, IDs, embeddings or inference required."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys
assert __debug__
here=Path(__file__).resolve().parent
def read(f):
    with (here/f).open(encoding='utf-8-sig',newline='') as inp:
        return [{k:v if k in ('task','K') else int(v) for k,v in row.items()} for row in csv.DictReader(inp)]
def emit(f,rows):
    if '--write' in sys.argv:
        with (here/f).open('w',encoding='utf-8',newline='') as out:
            wr=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(rows)
    with (here/f).open() as g:
        saved=list(csv.DictReader(g))
    assert len(saved)==len(rows)
    for a,b in zip(rows,saved):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,str): assert v==b[k],(k,v,b[k])
            else:assert abs(v-float(b[k]))<1e-8,(k,v,b[k])
def groups(rs):
    d=defaultdict(list)
    for a in rs:
        assert a['n']>0
        d[(a['task'],a['stratum'])].append(a)
    return d
def boot(rs,categories):
    # Sampling joint correctness patterns within strata is equivalent to paired resampling of requests.
    rng=np.random.default_rng(5101)
    draw=np.zeros((10000,len(categories)),dtype=np.int64)
    for _,part in sorted(groups(rs).items()):
        co=defaultdict(int)
        for a in part:co[tuple(a[k] for k in categories)]+=a['n']
        vals=sorted(co);n=np.array([co[v] for v in vals])
        draw+=rng.multinomial(n.sum(),n/n.sum(),size=len(draw))@np.asarray(vals,dtype=np.int64)
    return dict(zip(categories,draw.T))
def stat(panel,tag,r,key,*,comparison='change'):
    n=sum(t['n'] for t in r)
    c=key({k:sum(z['n']*z[k] for z in r) for k in cats})
    rngv=key(B)
    lo,hi=np.percentile(100*rngv/n,[2.5,97.5])
    gains=sum(z['n']*max(0,key(z)) for z in r)
    harms=sum(z['n']*max(0,-key(z)) for z in r)
    assert gains-harms==c
    return dict(panel=panel,setting=K,contrast=tag,quantity=comparison,n=n,positive_units=gains,negative_units=harms,net=c,pp=100*c/n,lo=lo,hi=hi)
def panel_range(table,panel):
    return [r for r in table if (r['task']=='MICCS')==(panel=='MICCS')]
def counts(rs,ms):
    return {k:sum(z['n']*z[k] for z in rs) for k in ms}
def delta(y,x):return lambda d:d[y]-d[x]
def I(d):return d['RT']-d['FT']-d['RE']+d['FE']
def shift(d,a,b):return d[a]-d[a+'10']-d[b]+d[b+'10']
def gain(d,a):return d[a]-d[a+'10']
def mr(rs,name):
    by=defaultdict(list)
    for (t,i),part in groups(rs).items():
        by[t].append(sum(a['n']*a[name] for a in part)/sum(a['n'] for a in part))
    return 100*np.mean([np.mean(g) for g in by.values()])
pat=read('patterns.csv');moves=read('changes.csv');audit=read('audit.csv');width=read('width.csv')
table=[];intervals=[];motion=[];bytask=[]
for panel in ['Six','MICCS']:
    m=panel_range(moves,panel)
    assert len(groups(m))==(199 if panel=='Six' else 17)
    for K in ['3','4','6','10','all']:
        r=[s for s in panel_range(pat,panel) if s['K']==K]
        n=sum(s['n'] for s in r)
        assert n==(5421 if panel=='Six' else 8800)
        cats='NE NT RE RT FE FT ST'.split()
        c=counts(r,cats)
        B=boot(r,cats)
        v=stat(panel,'RT-FT',r,delta('RT','FT'))
        intervals.extend([v,stat(panel,'RE-FE',r,delta('RE','FE')),stat(panel,'I(R,F)',r,I,comparison='interaction')])
        ac=[s for s in panel_range(audit,panel) if s['K']==K]
        diag=counts([dict(s,n=1) for s in ac],['comparisons','one','two','three','skipped','repeat','short_despite_pool','reused'])
        assert diag['short_despite_pool']==diag['one']+diag['two']
        assert diag['comparisons']==sum(diag[k] for k in ['one','two','three'])
        if K!='all':
            ww=[s for s in panel_range(width,panel) if s['K']==K]
            assert sum(s['queries']*s['class_count'] for s in ww)==diag['comparisons']
            exhausted=sum(s['already_full'] for s in ww)
        else:exhausted=sum(s['class_count'] for s in panel_range(width,panel) if s['K']=='10')
        dd=sum(a['n']*a['different'] for a in r)
        assert dd>=v['positive_units']+v['negative_units']
        if K=='3':assert dd==0 and c['FT']==c['RT']==c['NT']
        if K in ('10','all'):
            for k in ('FE','FT','RE','RT'):
                for ck,s in groups(r).items():
                    v1=counts(s,[k])[k]
                    z=k if K=='all' else k+'10'
                    assert v1==counts(groups(m)[ck],[z])[z]
        table.append(dict(panel=panel,K=K,n=n,**c,fix=v['positive_units'],loss=v['negative_units'],different=dd,
                        RT_minus_FT=v['net'],pp=v['pp'],lo=v['lo'],hi=v['hi'],MR_RT=mr(r,'RT'),MR_FT=mr(r,'FT'),
                        I_RF=I(c),I_RN=c['RT']-c['NT']-c['RE']+c['NE'],fully_covered_intents=exhausted,**diag))
        for task in sorted(set(a['task'] for a in r)):
            z=[a for a in r if a['task']==task]
            bytask.append(dict(task=task,K=K,n=sum(t['n'] for t in z),**counts(z,cats),fix=sum(t['n']*max(0,t['RT']-t['FT']) for t in z),loss=sum(t['n']*max(0,t['FT']-t['RT']) for t in z)))
    K='all_minus_10'
    cats='RE10 RT10 FE10 FT10 RE RT FE FT'.split()
    B=boot(m,cats)
    for k in 'RE RT FE FT'.split():motion.append(stat(panel,k,m,lambda d:gain(d,k)))
    motion.extend([stat(panel,'difference_on_edges',m,lambda d:shift(d,'RE','FE'),comparison='interaction'),
                   stat(panel,'difference_on_triangles',m,lambda d:shift(d,'RT','FT'),comparison='interaction'),
                   stat(panel,'change_in_I(R,F)',m,lambda d:shift(d,'RT','FT')-shift(d,'RE','FE'),comparison='interaction')])
emit('table.csv',table)
emit('intervals.csv',intervals)
emit('wide.csv',motion)
emit('by_catalog.csv',bytask)
for row in table:print(row['panel'],row['K'],row['RT_minus_FT'],*(round(row[k],4) for k in ('pp','lo','hi')))
for row in motion: print(row['panel'],row['contrast'],row['positive_units'],row['negative_units'],row['net'],*(round(row[k],4) for k in ('pp','lo','hi')))
print('Verified 10 pool comparisons and matched K=10 to All shifts.')

