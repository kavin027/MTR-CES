"""Replay the eight-dataset results. Python 3.10+ and NumPy. No model or network."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import csv,sys
from statistics import mean
P=Path(__file__).resolve().parent
DS='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
SHORT=dict(zip(DS+['Average'],'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split()))
SET=['full','cap10']
M=['Near3','FW3','FT','CES','FW4']
def read(f):
    with (P/f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def emit(name,data,write):
    if write:
        with (P/name).open('w',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader();w.writerows(data)
    orig=read(name);assert len(orig)==len(data)
    for x,y in zip(orig,data):
        assert x.keys()==y.keys()
        for k,v in y.items():
            if isinstance(v,str):assert x[k]==v
            else:assert abs(float(x[k])-v)<1e-8,(k,x[k],v)
def keys(d):return d['dataset'],d['setting']
def tot(rows,f):return sum(int(r['n'])*f(r) for r in rows)
def cnt(rows,key):return tot(rows,lambda r:int(r[key]))
def check(write=False):
    D=read('decisions.csv'); assert len(D)==16
    Z=read('../geometry/patterns.csv')
    A=read('ac_counts.csv')
    B=read('passes.csv')
    AA=read('../geometry/miss-sums.csv')+read('ac_angle.csv')
    T=read('../efficiency/table26.csv')
    U=read('ac_fw.csv')
    full=read('../wider/metrics.csv'); fits=read('../fits/table9.csv')
    inp=read('../interpolation/joint.csv')+read('../paths/acid_paths.csv')
    fwrows=[];geo=[];composition=[]
    for s in SET:
        for ds in DS:
            e=(ds,s)
            d=next(r for r in D if keys(r)==e)
            a=next(r for r in AA if (r.get('catalog',r.get('dataset')),r['setting'])==e)
            wider=next(r for r in full if keys(r)==e)
            n=int(wider['n']);assert n==int(d['n'])
            m=int(wider['classes'])
            task=[r for r in inp if (r['task'],r['budget'])==e]
            assert sum(int(r['n']) for r in task)==n
            counter=defaultdict(Counter)
            for r in task:
                for k in ('NT','RT','FT','RE','FS'):
                    counter[r['label']][k]+=int(r['n'])*int(r[k])
                counter[r['label']]['n']+=int(r['n'])
            for comp in ['NT','FT','RE']:
                a1=[row['RT']-row[comp] for row in counter.values()]
                composition.append(dict(dataset=ds,setting=s,reference=comp,intents=len(a1),higher=sum(k>0 for k in a1),equal=a1.count(0),lower=sum(k<0 for k in a1)))
            if ds=='ACID':
                p=[r for r in A if r['setting']==s]
                assert not tot(p,lambda r:not int(r['same']) and any(int(r[g]) for g in ('original','half','sides','scan')))
                assert tot(p,lambda r:int(r['guard']) and not int(r['scan']))==(4432 if s=='full' else 479)
                changes,win,same,hit,chit,reach,passed='changes winner same hit hit_C reaches scan'.split()
                u=[r for r in U if r['setting']==s]
                assert sum(int(r['n']) for r in u)==n
                for method in M:
                    correct=cnt(u,method)
                    vals=defaultdict(lambda:[0,0])
                    for r in u:
                        v=vals[r['label']];v[0]+=int(r['n'])*int(r[method]);v[1]+=int(r['n'])
                    assert len(vals)==len(counter)
                    fwrows.append(dict(dataset=ds,setting=s,method=method,acc=100*correct/n,mr=100*mean(i/j for i,j in vals.values())))
            else:
                p=[r for r in Z if (r['task'],r['setting'])==e]
                changes,win,same,hit,chit,reach,passed='differing_intents original_winner_differs same_C initial_hit C_hit rival_reaches_initial scan_pass'.split()
                assert not tot(p,lambda r:int(r[passed]) and not int(r[same]))
                for method in M:
                    rr=next(r for r in T if (r['task'],r['setting'],r['method'])==(ds,s,method))
                    fwrows.append(dict(dataset=ds,setting=s,method=method,acc=float(rr['acc']),mr=float(rr['mr'])))
            for r,k in zip(fwrows[-5:],'NT FS FT RT'.split()):
                assert abs(r['acc']-100*cnt(task,k)/n)<1e-9
                assert abs(r['mr']-100*mean(v[k]/v['n'] for v in counter.values()))<1e-9
            assert sum(int(r['n']) for r in p)==n and cnt(p,changes)==int(a['different'])
            assert cnt(p,hit)==int(wider['CES_hits']) and cnt(p,chit)==int(wider['C_hits'])
            assert cnt(p,same)==int(wider['CES_C_same'])
            anydiff=tot(p,lambda r:int(r[changes])>0)
            retained=tot(p,lambda r:int(r[win]) and int(r[same]))
            changed=n-cnt(p,same)
            assert not tot(p,lambda r:not int(r[same]) and not int(r[reach]))
            tab=[anydiff,retained,changed,cnt(p,reach),tot(p,lambda r:int(r[chit]) and not int(r[hit])),tot(p,lambda r:int(r[hit]) and not int(r[chit])),tot(p,lambda r:int(r[passed]) and int(r[changes])>0),cnt(p,passed)]
            assert tab==[int(d[k]) for k in 'changed winner switch reaches fixes losses passed_diff scan'.split()]
            den=int(a.get('usable',a['different']))
            assert den>0 and den<=int(a['different']) and int(a.get('all_pairs',a.get('pairs')))%n==0 and int(a.get('all_pairs',a.get('pairs')))>=m*n,(ds,s,a,m,n)
            vals={k:100*float(a[k+'_sum'])/den for k in ('angle','sequential','joint')}
            assert 0<=vals['angle']<=vals['sequential']<=vals['joint']<=100+1e-8
            q=[r for r in B if keys(r)==e];assert sum(int(r['n']) for r in q)==n
            for k in ('original','half','sides'):
                vals['pool_'+k]=100*int(d[k])/int(d['pools'])
                vals['label_'+k]=100*cnt(q,k)/n
                if ds=='ACID':assert cnt(p,k)==cnt(q,k)
            assert 0<=vals['pool_original']<=vals['pool_half']<=vals['pool_sides']<=100
            assert 0<=vals['label_original']<=vals['label_half']<=vals['label_sides']<=100
            geo.append(dict(dataset=ds,setting=s,any=100*anydiff/n,rivals=100*(anydiff-retained-changed)/n,winner=100*retained/n,switch=100*changed/n,scan=100*tab[-1]/n,**vals))
        for method in M:
            rs=[rr for rr in fwrows if rr['setting']==s and rr['method']==method]
            assert len(rs)==8
            fwrows.append(dict(dataset='Average',setting=s,method=method,**{k:mean(r[k] for r in rs) for k in ('acc','mr')}))
        rs=geo[-8:]
        geo.append(dict(dataset='Average',setting=s,**{k:mean(r[k] for r in rs) for k in rs[0] if k not in ['dataset','setting']}))
        for group in ['Six','MICCS']:
            subset=DS[:6] if group=='Six' else ['MICCS']
            pools=next(r for r in read('../geometry/pools.csv') if (r['panel'],r['budget'])==(group,s))
            for k in ['pools','original','half','sides']:
                assert sum(int(d[k]) for d in D if d['setting']==s and d['dataset'] in subset)==int(pools['n' if k=='pools' else k])
            for k in ['original','half','sides']:
                prev=next(r for r in read('../geometry/passes.csv') if (r['panel'],r['budget'],r['bound'])==(group,s,'sharp' if k=='sides' else k))
                assert cnt([r for r in B if r['dataset'] in subset and r['setting']==s],k)==int(prev['pass'])
    assert sum(int(v.get('all_pairs',v.get('pairs'))) for v in AA)==4822178
    assert sum(int(v['different']) for v in AA)==210947
    assert sum(int(v['false_bound']) for v in AA)==150991
    sensitivity=read('sensitivity.csv')
    diffs={}
    for study,t,s,v in {(r['study'],r['dataset'],r['setting'],r['variant']) for r in sensitivity}:
        sub=[r for r in sensitivity if (r['study'],r['dataset'],r['setting'],r['variant'])==(study,t,s,v)]
        assert sum(int(r['n']) for r in sub)==int(next(r['n'] for r in D if keys(r)==(t,s)))
        gap=cnt(sub,'RT')-cnt(sub,'NT')
        diffs[t,s,v]=(gap,gap-cnt(sub,'RE')+cnt(sub,'NE'))
    ex=[diffs[t,'cap10',str(j)][0] for t in DS[:7] for j in range(1,6)]
    assert len(ex)==35 and sum(x>0 for x in ex)==30 and ex.count(0)==2
    assert sum(diffs['SNIPS','cap10',str(j)][0]<0 for j in range(1,6))==3
    assert all(diffs['MICCS','cap10',str(j)][0]>0 for j in range(6))
    assert round(100*mean(diffs['MICCS','cap10',str(j)][0] for j in range(6))/8800,2)==1.90
    assert [diffs[t,'cap10',u][1] for t in ('BANKING77','HWU64') for u in ('BGE','MPNet')]==[10,8,11,-9]
    for b in SET:
        g=[r for r in read('ac_time.csv') if r['setting']==b]
        assert len(g)==384 and len(set((r['row'],r['pass']) for r in g))==384
        def single(i):return [int(r['ns'])/1e6 for r in g if int(r['row'])==i]
        t=np.array([single(i) for i in np.linspace(0,11041,128,dtype=int)])
        assert t.shape==(128,3)
        latency=np.percentile(np.median(t,axis=1),95)
        assert round(float(latency),1)==(102.3 if b=='full' else 100.6)
    emit('certificates.csv',geo,write);emit('comparison.csv',fwrows,write);emit('intents.csv',composition,write)
    print('PASS 50,526 decisions, paired completions, support bounds, 16 FW4 comparisons, ACID P95, intent counts.')
if __name__=='__main__':check('--write' in sys.argv)
