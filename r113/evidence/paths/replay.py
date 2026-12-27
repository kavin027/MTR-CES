"""Table 11, paired with Table 10. Offline verification with Python and NumPy."""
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
# Joint correctness counts for T, E and H. Marginal checks are done by intent.
raw=defaultdict(Counter)
cols='NT FT RT NE FE RE NH FH RH'.split()
marginal=Counter()
for r in read('../interpolation/joint.csv')+read('acid_paths.csv'):
    t,s,g=r['task'],r['budget'],int(r['label'])
    n=int(r['n']); z=tuple(int(r[x]) for x in cols)
    assert set(z)<={0,1} and n>0 and t in tasks and s in settings
    raw[t,s,g][z]+=n
    if t=='ACID':marginal[s,g,z[:6]]+=n
check=Counter()
for r in read('../selection/acid_pools/patterns.csv'):
    if r['K']=='all':check['full',int(r['stratum']),tuple(int(r[x]) for x in cols[:6])]+=int(r['n'])
for r in read('../interaction/acid_cap.csv'):
    check['cap10',int(r['label']),tuple(int(r[x]) for x in cols[:6])]+=int(r['n'])
assert marginal==check and sum(check.values())==22084
for t in tasks:
    a,b=[{g:sum(v.values()) for (task,reg,g),v in raw.items() if (task,reg)==(t,s)} for s in settings]
    assert a==b and sum(a.values())==n0[t]
ref={(r['dataset'],r['setting'],r['pair']):r for r in read('../interaction/table10.csv')}
rows=[];counts=[]
def ci(z):return np.percentile(z,[2.5,97.5])
def append(t,s,point,draw):
    # Include the observed data as row zero, separate from bootstrap replicates.
    u=np.vstack((point,draw))
    T,E,H=np.split(u,3,axis=1)
    diffs=[]
    for tag,gain in [('EH',H-E),('HT',T-H)]:
        d=gain[:,2,None]-gain[:,:2]
        diffs.append(d)
        row=dict(dataset=t,setting=s,step=tag)
        for key,z in zip(('N','F','R','RN','RF'),np.column_stack([gain,d]).T,strict=True):
            row[key]=z[0];row[key+'_lo'],row[key+'_hi']=ci(z[1:])
        rows.append(row)
    I=(T[:,2,None]-T[:,:2])-(E[:,2,None]-E[:,:2])
    np.testing.assert_allclose(diffs[0]+diffs[1],I,rtol=0,atol=1e-10)
    for j,pair in enumerate(('RN','RF')):
        refrow=ref[t,s,pair]
        np.testing.assert_allclose([I[0,j],*ci(I[1:,j])],[float(refrow[x]) for x in ('interaction','lo','hi')],rtol=0,atol=1e-9)
def allocate(stream,num,patterns):
    keys=sorted(patterns)
    freq=np.array([patterns[k] for k in keys])
    out=num[:,None] if len(keys)==1 else stream.multinomial(num,freq/freq.sum())
    assert np.array_equal(out.sum(1),num)
    return keys,out
B=10000
checks=[];mr_steps=[]
def interactions(t,s,metric,g):
    # g includes the observed rates as row zero, followed by paired draws.
    if metric=='mr':
        T,E,H=np.split(g,3,axis=1)
        for step,part in [('EH',H-E),('HT',T-H)]:
            for name,vals in zip('NFR',part.T,strict=True):
                lo,hi=ci(vals[1:])
                mr_steps.append(dict(dataset=t,setting=s,step=step,selector=name,pp=vals[0],lo=lo,hi=hi))
    gain=g[:,:3]-g[:,3:6]
    dif=gain[:,2,None]-gain[:,:2]
    for j,name in enumerate(('N','F','R','RN','RF')):
        v=np.column_stack((gain,dif))[:,j]
        lo,hi=ci(v[1:])
        checks.append(dict(dataset=t,setting=s,metric=metric,method=name,pp=v[0],lo=lo,hi=hi))
        if metric=='acc' and j>=3:
            z=ref[t,s,name]
            np.testing.assert_allclose([v[0],lo,hi],[float(z[k]) for k in ('interaction','lo','hi')],atol=1e-9,rtol=0)
        if metric=='mr' and t=='Average' and j>=3:
            z=next(r for r in read('../selection/paired6.csv') if r['setting']==s and r['metric']=='mr' and r['reference']==('Near3' if name=='RN' else 'FT'))
            diff=g[:,2]-g[:,j-3]
            np.testing.assert_allclose([diff[0],*ci(diff[1:])],[float(z[k]) for k in ('delta','lo','hi')],atol=1e-9,rtol=0)
        if t=='MICCS' and s=='cap10' and j<3:
            base=next(r for r in read('../interpolation/table12.csv') if r['selector']==name)
            assert abs(v[0]-float(base['pp' if metric=='acc' else 'mr_gain_pp']))<1e-9

for s in settings:
    rng=np.random.default_rng(5101)
    conditional=np.random.default_rng(np.random.SeedSequence([5101,1]))
    mid=np.random.default_rng(np.random.SeedSequence([5101,2]))
    estimates=[];samples=[];macro=[]
    for t in tasks:
        joint=np.zeros((B,9),dtype=np.int64)
        acc=Counter()
        sum_rates=np.zeros((B+1,9));num_labels=0
        for idx in sorted(key for key in raw if key[:2]==(t,s)):
            before=joint.copy()
            by_final=defaultdict(Counter); by_both=defaultdict(Counter)
            for k,n in raw[idx].items():
                by_final[k[:3]][k[3:6]]+=n
                by_both[k[:6]][k[6:]]+=n
                acc[k]+=n
            outcomes=sorted(by_final)
            w=np.array([sum(by_final[z].values()) for z in outcomes])
            draws=rng.multinomial(w.sum(),w/w.sum(),size=B)
            for z,amount in zip(outcomes,draws.T):
                joint[:,:3]+=amount[:,None]*np.array(z)
                edges,parts=allocate(conditional,amount,by_final[z])
                joint[:,3:6]+=parts@np.array(edges)
                for e,num in zip(edges,parts.T):
                    hybrids,per_h=allocate(mid,num,by_both[z+e])
                    joint[:,6:]+=per_h@np.array(hybrids)
            group=sum(n*np.array(k) for k,n in raw[idx].items())
            sum_rates+=np.vstack([group,joint-before])*(100./w.sum());num_labels+=1
        macro.append(sum_rates/num_labels)
        interactions(t,s,'mr',macro[-1])
        n=n0[t];assert sum(acc.values())==n
        total=sum(v*np.array(k) for k,v in acc.items())
        for tag,src,dst in [('EH',3,6),('HT',6,0)]:
            for i,method in enumerate('NFR'):
                a,b=src+i,dst+i
                fixes=sum(v for k,v in acc.items() if k[b]>k[a])
                losses=sum(v for k,v in acc.items() if k[a]>k[b])
                assert fixes-losses==total[b]-total[a]
                counts.append(dict(dataset=t,setting=s,step=tag,selector=method,n=n,before=total[a],
                                   after=total[b],fixes=fixes,losses=losses,net=fixes-losses))
        estimates.append(total*(100./n));samples.append(joint*(100./n))
        append(t,s,estimates[-1],samples[-1])
        interactions(t,s,'acc',np.vstack([estimates[-1],samples[-1]]))
    append('Average',s,np.mean(estimates,axis=0),np.mean(samples,axis=0))
    interactions('Average',s,'mr',np.mean(macro,axis=0))
    interactions('Average',s,'acc',np.vstack([np.mean(estimates,axis=0),np.mean(samples,axis=0)]))
write_check('gains.csv',checks)
write_check('mr_steps.csv',mr_steps)
write_check('table11.csv',rows)
write_check('counts.csv',counts)
print('PASS Table 11. 50,526 matched decisions, 36 step rows, all Table 10 interactions and intervals reproduced.')

