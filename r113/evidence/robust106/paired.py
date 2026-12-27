"""Replay paired uncertainty for fixed systems and the scope of guarded checks."""
from pathlib import Path
from collections import defaultdict
import csv, sys, io
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
def rows(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def save(name,records):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    f=here/name
    if '--write' in sys.argv:
        f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue(),name
def intervals():
    data=rows('parser105/outcomes.csv')
    audit={(v['setting'],v['vs']):v for v in rows('robust106/weighting.csv')}
    cats=sorted({v['task'] for v in data})
    records=[]
    for j,setting in enumerate(('full','cap10')):
        rng=np.random.default_rng([106,9481,j])
        methods=('SCA','InCA','DLNR')
        counts=defaultdict(lambda:defaultdict(int))
        for v in data:
            if v['budget']==setting:
                joint=tuple(int(v['RT'])-int(v[k+'_new']) for k in methods)
                counts[v['task'],int(v['stratum'])][joint]+=int(v['n'])
        draws=np.zeros((len(cats),10000,3),dtype=np.int32)
        sizes=np.zeros(len(cats),dtype=np.int32)
        net=np.zeros((len(cats),3),dtype=np.int32)
        for (task,_),pattern in sorted(counts.items()):
            d=cats.index(task);k=sorted(pattern)
            n=np.asarray([pattern[t] for t in k]);size=int(n.sum())
            sizes[d]+=size
            arr=np.asarray(k,dtype=np.int32)
            draws[d]+=rng.multinomial(size,n/size,10000)@arr
            net[d]+=n@arr
        assert len(cats)==8 and sizes.sum()==25263
        for k,method in enumerate(methods):
            a=audit[setting,method]
            assert int(a['net'])==net[:,k].sum()
            for est in ('equal','pooled'):
                weights=(100/len(cats)/sizes if est=='equal' else np.full(8,100/sizes.sum()))
                pp=sum(net[:,k]*weights)
                assert abs(pp-float(a[est+'_pp']))<1e-8
                lo,hi=np.percentile((draws[:,:,k]*weights[:,None]).sum(0),[2.5,97.5])
                records.append(dict(setting=setting,vs=method,weight=est,pp=f'{pp:.8f}',lo=f'{lo:.8f}',hi=f'{hi:.8f}'))
    save('fixed_ci.csv',records)
def guards():
    data=rows('coverage/ac_counts.csv')
    rows_out=[]
    for s in ('full','cap10'):
        z=[r for r in data if r['setting']==s]
        count=lambda key:sum(int(r['n']) for r in z if key(r))
        total=count(lambda r:True)
        unchecked=count(lambda r:r['scan']=='0')
        guard=count(lambda r:r['guard']=='1' and r['scan']=='0')
        assert count(lambda r:r['guard']=='1' and r['scan']=='1')==0
        assert count(lambda r:r['same']=='0' and r['scan']=='1')==0
        q=next(r for r in rows('coverage/decisions.csv') if r['dataset']=='ACID' and r['setting']==s)
        assert total==11042 and int(q['scan'])==total-unchecked
        rows_out.append(dict(setting=s,task='ACID',total=total,pass_scan=total-unchecked,inconclusive=unchecked,guard_present=guard,other=unchecked-guard))
    save('guards.csv',rows_out)
if __name__=='__main__':
    intervals()
    guards()
    print('PASS Paired fixed external systems and numerical guard counts.')
