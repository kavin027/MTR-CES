"""Table 10 and the ACID rows of Table 13. Offline verification with Python and NumPy."""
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
# Each key is (T indicators in N,F,R order; E indicators in N,F,R order).
raw=defaultdict(Counter)
def add(t,s,g,r):
    k=tuple(int(r[x]) for x in 'NT FT RT NE FE RE'.split())
    assert set(k)<={0,1} and int(r['n'])>0
    raw[t,s,int(g)][k]+=int(r['n'])
for r in read('../interpolation/joint.csv'):
    add(r['task'],r['budget'],r['label'],r)
for r in read('../selection/acid_pools/patterns.csv'):
    if r['K']=='all':add('ACID','full',r['stratum'],r)
for r in read('acid_cap.csv'):add('ACID','cap10',r['label'],r)
observed=Counter()
for (t,s,g),w in raw.items():
    for k,n in w.items():observed[t,s,g,k[:3]]+=n
ref=Counter()
for r in read('../selection/patterns.csv'):
    ref[r['task'],r['setting'],int(r['stratum']),tuple(int(r[k]) for k in ('Near3','FT','CES'))]+=int(r['n'])
assert ref==observed and sum(ref.values())==50526
legacy=Counter()
for (t,s,g),w in raw.items():
    if t=='ACID':
        for (nt,ft,rt,ne,fe,re),n in w.items():legacy[s,ne,nt,re,rt]+=n
assert legacy==Counter({(r['budget'],*[int(r[k]) for k in ('NE','NT','RE','RT')]):int(r['n'])
                        for r in read('../competition/acid.csv')})
for t in tasks:
    a,b=[{g:sum(v.values()) for (task,reg,g),v in raw.items() if (task,reg)==(t,s)} for s in settings]
    assert a==b and sum(a.values())==n0[t]
bench={(r['setting'],r['reference']):r for r in read('../selection/paired6.csv') if r['metric']=='acc'}
prior={(r['panel'],r['setting'],r['pair']):r for r in read('../interpolation/table13.csv')}
rows=[]; counts=[]; flows=[]
B=10000
def ci(v):return tuple(np.percentile(v,[2.5,97.5]))
def contrast(task,setting,pair,rates,draws):
    m=0 if pair=='RN' else 1
    # Quantities in percentage points, computed before rounding.
    edge=rates[5]-rates[3+m]; final=rates[2]-rates[m]
    e=draws[:,5]-draws[:,3+m]; f=draws[:,2]-draws[:,m]
    a,b=ci(e);c,d=ci(f);lo,hi=ci(f-e)
    if task=='Average':
        ref=bench[setting,'Near3' if pair=='RN' else 'FT']
        np.testing.assert_allclose([final,c,d],[float(ref[x]) for x in ('delta','lo','hi')],rtol=0,atol=1e-9)
    rows.append(dict(dataset=task,setting=setting,pair=pair,edge=edge,edge_lo=a,edge_hi=b,
                     final=final,final_lo=c,final_hi=d,interaction=final-edge,lo=lo,hi=hi))
def contributions(k,j):
    xt,rt,xe,re=k[j],k[2],k[3+j],k[5]
    return (xe*re,xe*re*(rt-xt),(1-xe)*(1-re)*(rt-xt),(xe!=re)*((rt-re)-(xt-xe)),
            xe*re*rt*(1-xt),xe*re*xt*(1-rt))
for s in settings:
    # This marginal draw exactly reproduces Tables 6 and 8. Conditional allocation
    # preserves all six outcomes for each sampled request, including E/T dependence.
    rng=np.random.default_rng(5101)
    conditional=np.random.default_rng(np.random.SeedSequence([5101,1]))
    estimates=[]; samples=[]
    for t in tasks:
        total=np.zeros(6,dtype=np.int64)
        joint=np.zeros((B,6),dtype=np.int64)
        acc=Counter()
        if t=='ACID':flow=np.zeros((B,2,6),dtype=np.int64)
        for idx in sorted(key for key in raw if key[:2]==(t,s)):
            by_final=defaultdict(Counter)
            for k,n in raw[idx].items():
                by_final[k[:3]][k[3:]]+=n
                total+=n*np.array(k)
                acc[k]+=n
            outcomes=sorted(by_final)
            w=np.array([sum(by_final[z].values()) for z in outcomes])
            draws=rng.multinomial(w.sum(),w/w.sum(),size=B)
            for z,amount in zip(outcomes,draws.T):
                joint[:,:3]+=amount[:,None]*np.array(z)
                edges=sorted(by_final[z])
                freq=np.array([by_final[z][e] for e in edges])
                if len(edges)==1:parts=amount[:,None]
                else:parts=conditional.multinomial(amount,freq/freq.sum())
                assert np.array_equal(parts.sum(1),amount)
                joint[:,3:]+=parts@np.array(edges)
                if t=='ACID':
                    for j in range(2):flow[:,j]+=parts@np.array([contributions(z+e,j) for e in edges])
        n=n0[t];assert sum(acc.values())==n
        estimates.append(total*(100./n));samples.append(joint*(100./n))
        for j,pair in enumerate(('RN','RF')):
            contrast(t,s,pair,estimates[-1],samples[-1])
            def step(col1,col0):
                return sum(v for k,v in acc.items() if k[col1]>k[col0])
            I=int(total[2]-total[j]-total[5]+total[3+j])
            assert I==step(2,5)-step(5,2)-step(j,j+3)+step(j+3,j)
            assert abs(rows[-1]['interaction']-100.*I/n)<1.e-10
            if t=='MICCS':
                assert I==int(prior[t,s,pair]['interaction'])
            counts.append(dict(dataset=t,setting=s,pair=pair,n=n,**dict(zip('NT FT RT NE FE RE'.split(),total)),
                               joint_fixes=step(2,j),joint_losses=step(j,2),edge_fixes=step(5,j+3),edge_losses=step(j+3,5),
                               within_R_fixes=step(2,5),within_R_losses=step(5,2),within_X_fixes=step(j,j+3),within_X_losses=step(j+3,j),
                               interaction_count=I))
            if t=='ACID':
                den,P,Q,U,ox,orr=sum(v*np.array(contributions(k,j)) for k,v in acc.items())
                assert P==ox-orr and P+Q+U==I and flow[:,j,0].min()>0
                a,b=ci(100*flow[:,j,1]/flow[:,j,0])
                flows.append(dict(setting=s,X=pair[1],n11=den,X_only=ox,R_only=orr,P=P,Q=Q,U=U,I_n=I,rate=100*P/den,lo=a,hi=b))
    for pair in ('RN','RF'):
        contrast('Average',s,pair,np.mean(estimates,axis=0),np.mean(samples,axis=0))
        k=[r for r in rows if r['setting']==s and r['pair']==pair and r['dataset']!='Average']
        print(s,pair,'mean edge, final, I, lo, hi',*[round(float(rows[-1][x]),5) for x in ('edge','final','interaction','lo','hi')],
              'positive I',sum(float(x['interaction'])>1e-9 for x in k))
for s in settings:
    for pair in ('RN','RF'):
        pooled=sum(c['interaction_count'] for c in counts if c['setting']==s and c['pair']==pair and c['dataset'] in tasks[:6])
        assert pooled==int(prior['Six',s,pair]['interaction'])
write_check('table10.csv',rows)
write_check('counts.csv',counts)
write_check('acid_flows.csv',flows)
print('PASS Table 10: 36 rows, all 50,526 paired decisions and four ACID rows of Table 13.')

