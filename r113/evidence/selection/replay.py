"""Verify Tables 6-8 from anonymized joint frequencies and reassignment summaries."""
from pathlib import Path
from collections import Counter, defaultdict
import sys, csv, subprocess
import numpy as np

D=Path(__file__).resolve().parent
assert __debug__
T=['BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS','ACID']
S=('full','cap10')
sizes=dict(zip(T,[3080,1076,224,345,448,248,8800,11042]))
intents=dict(zip(T,[77,64,7,11,28,21,17,175]))
keys=['3','4','6','10','all']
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

subprocess.run([sys.executable,'-B',str(D/'check6.py')],check=True)
base=read('patterns.csv')
ref={(r['task'],r['setting']):r for r in read('table6.csv')}
r6=[]; orig={}
for s in S:
    names=['Near3','FT','CES']
    orig[s]=patterns([r for r in base if r['setting']==s],names)
    for target,draws,point in zip(('acc','mr'),bootstrap(orig[s]),rates(orig[s])):
        for j,comp in enumerate(names[:2]):
            d=point[2]-point[j]
            assert abs(d-float(ref['Mean',s]['gain_'+target+'_'+comp]))<1.e-8
            lo,hi=ci(draws[:,2]-draws[:,j])
            r6.append(dict(setting=s,metric=target,reference=comp,delta=d,lo=lo,hi=hi))
emit('paired6.csv',r6)
print('PASS Table 6: stratified paired differences and intervals with equal dataset weights.')
if '--only6' in sys.argv:sys.exit()

def pooled_input(file):
    return read('../pools/'+file+'.csv')+read('acid_pools/'+file+'.csv')
P=pooled_input('patterns')
audit={(a['task'],a['K']):a for a in pooled_input('audit')}
individual={(a['task'],a['K']):a for a in pooled_input('by_catalog')}
assert len(individual)==len(audit)==40
tab8=[]; cats='NE NT RE RT ST FE FT'.split()
for k in keys:
    subset=[r for r in P if r['K']==k]
    cells=patterns(subset,cats)
    score,mr=rates(cells)
    refit=patterns(subset,['NT','FT','RT'])
    if k=='all':assert refit==orig['full']
    if k=='3':
        assert all(r['NT']==r['ST']==r['FT']==r['RT'] and int(r['different'])==0 for r in subset)
    for t in T:
        a=audit[t,k]; q=individual[t,k]
        assert sizes[t]==int(a['n'])==int(q['n'])
        assert sum(int(a[m]) for m in ('one','two','three'))==int(a['comparisons'])==sizes[t]*intents[t]
        assert int(a['one'])+int(a['two'])==int(a['repeat'])+int(a['skipped'])
        sel=[x for x in subset if x['task']==t]
        for f in cats:
            assert sum(int(x['n'])*int(x[f]) for x in sel)==int(q[f])
        assert sum(int(x['n']) for x in sel if int(x['RT'])>int(x['FT']))==int(q['fix'])
        assert sum(int(x['n']) for x in sel if int(x['RT'])<int(x['FT']))==int(q['loss'])
        assert int(q['NT'])==int(individual[t,'all']['NT'])
    A,M=bootstrap(refit)
    lo,hi=ci(A[:,2]-A[:,1]); d=score[3]-score[6]
    if k=='all':assert np.allclose([d,lo,hi],[r6[1][m] for m in ['delta','lo','hi']])
    tab8.append(dict(K=k,**dict(zip(cats,score)),RT_minus_FT=d,lo=lo,hi=hi,
                        **{'MR_'+m:v for m,v in zip(cats,mr)}))
emit('table8.csv',tab8)
# Pair K=10 with K=All before computing the change in the RT-FT gap.
trans=pooled_input('changes')
names='RE RT FE FT'.split()
for k,suffix in [('10','10'),('all','')]:
    assert patterns([v for v in P if v['K']==k],names)==patterns(trans,[m+suffix for m in names])
c=patterns(trans,[v+'10' for v in names]+names)
shift=[]
def compare(v):
    edge=v[...,4]-v[...,6]-(v[...,0]-v[...,2])
    tri=v[...,5]-v[...,7]-(v[...,1]-v[...,3])
    return (v[...,5]-v[...,1],v[...,7]-v[...,3],tri,edge,tri-edge)
for m,q,t in zip(('acc','mr'),rates(c),bootstrap(c)):
    for contrast,delta,hist in zip(('RT','FT','RT-FT','RE-FE','interaction'),compare(q),compare(t)):
        lo,hi=ci(hist)
        shift.append(dict(metric=m,All_minus_10=contrast,delta=delta,lo=lo,hi=hi))
emit('width8.csv',shift)
print('PASS Table 8: all 40 dataset-by-width comparisons, paired changes and Full match to Table 6.')
if '--only68' in sys.argv:sys.exit()

methods={'NT':'Near3','FT':'FT','RT':'CES','pair-FT':'FT','pair-RT':'CES'}
V={}
checks=read('../shuffle/checks.csv')+read('acid_shuffle/acid_checks.csv')
assert len(checks)==16
for row in checks:
    t,s=row['task'],row['budget']
    assert row['input_check']==row['prediction_check']=='match'
    assert row['donor_check']==('shared' if t=='ACID' else 'match')
    assert float(row['max_replay_error'])<1.e-10
    assert int(row['cells'])==sizes[t]*intents[t]
    if s=='full':
        a=audit[t,'all']
        assert [a[k] for k in ('one','two','skipped','repeat')]==[row[k] for k in ('one','two','incomplete','repeat')]
for r in read('../shuffle/assignments.csv')+read('acid_shuffle/acid_assignments.csv'):
    t,s,b,i=r['task'],r['budget'],r['method'],int(r['rep'])
    assert (t,s,b,i) not in V and 0<=i<100
    n,orig,swap,fix,loss,flip,exposed,changed,eligible,cells=[int(r[z]) for z in
          'n own swap fix loss switch exposed changed eligible cells'.split()]
    assert n==sizes[t] and cells==n*intents[t]
    assert 0<=exposed<=n and exposed<=changed<=eligible<=cells
    assert orig-swap==fix-loss and 0<=fix+loss<=flip<=n
    assert abs(float(ref[t,s][methods[b]+'_acc'])-100*orig/n)<1e-8
    assert abs(float(ref[t,s][methods[b]+'_mr'])-float(r['ownMR']))<1e-8
    V[t,s,b,i]=[100*exposed/n,100*orig/n,100*swap/n,100*(orig-swap)/n,float(r['swapMR'])]
assert len(V)==8000
tab7=[]; detail=[]; diff=[]
for s in S:
    drops={}
    for b in methods:
        rows=np.array([[V[t,s,b,i] for i in range(100)] for t in T])
        avg=rows.mean(axis=0)
        for t,block in zip(T+['Mean'],[*rows,avg]):
            p,acc,moved,d,mr=block.mean(axis=0)
            lo,hi=ci(block[:,3])
            assert abs(acc-moved-d)<1e-8
            item=dict(task=t,setting=s,method=b,changed=p,original=acc,reassigned=moved,drop=d,
                      p025=lo,p975=hi,mr_reassigned=mr)
            (tab7 if t=='Mean' else detail).append(item)
        drops[b]=avg[:,3]
    for b in ('NT','FT'):
        pair=drops['RT']-drops[b]
        lo,hi=ci(pair)
        diff.append(dict(setting=s,reference=b,extra_drop=pair.mean(),p025=lo,p975=hi))
emit('table7.csv',tab7)
emit('reassigned_by_dataset.csv',detail)
emit('paired7.csv',diff)
print('PASS Table 7: 8000 assignment summaries, 16 original score checks and matched anchor contrasts.')

