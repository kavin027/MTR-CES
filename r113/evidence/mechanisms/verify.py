"""Check aggregate mechanisms and replay the two paired interaction analyses."""
import csv
import os
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as Q

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

ROOT=Path(__file__).resolve().parent
TASKS='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
SETS=('full','cap10')
B=10_000

def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)

def numeric(row,*cols):
    return np.array([float(row[k]) for k in cols])

def structural():
    for s in SETS:
        a={d['method']:d for d in read('validation') if d['setting']==s}
        for d in a.values():
            close(100*int(d['correct'])/int(d['n']),float(d['acc']))
            close(int(d['correct'])-int(a['T']['correct']),int(d['fix_T'])-int(d['harm_T']))
            close(float(d['mr'])-float(a['T']['mr']),float(d['mr_T']))
        for m in ('R','I','N','FT'):
            p={d['catalog']:d for d in read('precision') if d['setting']==s and d['method']==m}
            for t in TASKS:
                d=p[t]
                close(100*int(d['k3_count'])/int(d['n']),float(d['k3']))
                assert float(d['k3'])<=float(d['k4'])<=float(d['k5'])
            for fields,fn in [(('n','k3_count','missed'),np.sum),(('k3','k4','k5','restricted'),np.mean)]:
                close(fn([numeric(p[t],*fields) for t in TASKS],axis=0),numeric(p['Mean8'],*fields))
        a={d['catalog']:d for d in read('separation') if d['setting']==s}
        for col in list(a['Mean8'])[2:]:
            f=np.mean if col.endswith('ratio') else np.sum
            close(f([float(a[t][col]) for t in TASKS]),float(a['Mean8'][col]))
        for d in a.values():
            for prefix in ('','shared_'):
                assert np.all(np.diff([int(d[prefix+'k'+str(k)]) for k in range(3,9)])<=0)
            assert int(d['shared_r'])+int(d['shared_ft'])<=int(d['same_two'])
        for x in ('I','F'):
            a=[d for d in read('matched') if d['setting']==s and d['base']==x]
            assert {d['catalog'] for d in a}==set(TASKS)
            for d in a:
                assert int(d['requests'])==2*int(d['pairs'])+int(d['leftover'])
                assert int(d['tested'])==int(d['zwin'])+int(d['mwin'])
                assert int(d['one_each'])==int(d['tested'])+int(d['agree'])+int(d['tied'])
            print(s,x,'matched z wins / tested',sum(int(d['zwin']) for d in a),sum(int(d['tested']) for d in a))
            a={d['dataset']:d for d in read('shared') if d['setting']==s and d['against']==x}
            cols=list(a['Average'])[3:]
            close(np.sum([numeric(a[t],*cols) for t in TASKS],axis=0),numeric(a['Average'],*cols))
            for d in a.values():
                net=int(d['net'])
                assert net==int(d['protected'])-int(d['harmed'])==int(d['lost_X'])-int(d['lost_R'])
                u,v=numeric(d,'only_change_own_net','only_change_rivals_net')
                close(numeric(d,'allocated_own','allocated_rivals'),[(u+net-v)/2,(v+net-u)/2])

def construction():
    # Unit vector family. Check all score orderings and the gap using rational arithmetic.
    for m in [2**j for j in range(10)]:
        t=Q(1,32*m)
        h=[Q(4,5),Q(4,5)*t,Q(4,25)+Q(3,5)*t]
        L=[4,2*t,Q(4,5)]
        g=[z*z/u for z,u in zip(h,L)]
        assert h[0]>h[2]>h[1]>0 and g[0]>g[2]>g[1]
        assert Q(3,5)>Q(3,5)-t/5>Q(9,25)+Q(3,5)*t>-Q(3,5)
        assert Q(4,25)/(Q(4,25)+Q(6,5)*t)>Q(9,16)
        assert (Q(4,5)-3*t/4)*(3*t/4-t/2)>0
        weight=Q(2,5)/(2-t)
        wb=(Q(2,5)-t*weight)/2
        assert 0<wb<1-weight
        assert Q(4,25)*t/(2-t)>Q(7,100)*t>t*t+9*m*t*t/16
    # Reverse case. Test projections on all faces of each of two triangles.
    q=np.array([0.,0.,1.])
    P=np.array([[4,1,8],[-3,-6,6],[0,9,0],[-8,-4,1]],float)/9
    def ranking(x):
        h=(P-x)@(q-x)
        return h,np.maximum(h,0)**2/np.maximum(np.sum((P-x)**2,axis=1),1.e-20)
    def project(x,v):
        step=(q-x)@(v-x)/((v-x)@(v-x))
        return x+np.clip(step,0,1)*(v-x)
    def dist(p):return (q-p)@(q-p)
    def fit(x,y,z):
        U=np.array([y-x,z-x]).T
        t=np.linalg.lstsq(U,q-x,rcond=None)[0]
        if t.min()>=0 and sum(t)<=1:return dist(x+U@t)
        return min(dist(project(i,j)) for i,j in [(x,y),(y,z),(z,x)])
    a,b,c,d=P
    assert list(np.argsort(-P@q))==[0,1,3,2]
    h,g=ranking(a)
    assert h.argmax()==3 and g[1]>g[3]>g[2]
    assert ranking(project(a,b))[1].argmax()==2 and ranking(project(a,d))[0].argmax()==1
    close([fit(a,b,d),fit(a,b,c)],[400/4547,9/101])

def joint_draw(patterns,prefix,streams):
    # Draw from grouped correct/incorrect patterns in the same order as the original analyses.
    n=sum(patterns.values())
    if prefix=='S':
        keys=sorted(patterns)
        if len(keys)==1:return np.multiply(n,keys[0])
        return streams[0].multinomial(n,[patterns[k]/n for k in keys],size=B)@np.array(keys)
    out=np.zeros((B,9),np.int64)
    def split(hist,count,level):
        grp=defaultdict(Counter)
        for k,m in hist.items():grp[k[:3]][k[3:]]+=m
        keys=sorted(grp)
        f=np.array([sum(grp[k].values()) for k in keys])
        if level==0:tot=streams[level].multinomial(count,f/f.sum(),size=B)
        elif len(keys)>1:tot=streams[level].multinomial(count,f/f.sum())
        else:tot=count[:,None]
        out[:,3*level:3*level+3]+=tot@np.array(keys)
        if level<2:
            for key,a in zip(keys,tot.T):split(grp[key],a,level+1)
    split(patterns,n,0)
    return out

def interactions():
    target={(d['setting'],d['catalog'],d['start'],d['control']):d for d in read('interactions')}
    data=defaultdict(lambda:defaultdict(list))
    for d in read('patterns'):
        data[d['setting'],d['catalog']][int(d['stratum'])].append(d)
    seq=np.random.default_rng(9901)
    for s in SETS:
        edge=[np.random.default_rng(seed) for seed in (5101,[5101,1],[5101,2])]
        for start,cols,streams in [('E','NT FT RT NE FE RE IE IT FS'.split(),edge),('S','IS IT RS RT FS FT'.split(),[seq])]:
            vals=[]
            for t in TASKS:
                rows=data[s,t]
                n=sum(int(r['n']) for z in rows.values() for r in z)
                panel=np.zeros((B+1,len(cols),2))
                for y in sorted(rows):
                    hist=Counter()
                    for d in rows[y]:
                        hist[tuple(int(d[c]) for c in cols)]+=int(d['n'])
                    x=joint_draw(hist,start,streams)
                    actual=np.array(list(hist.values()))@np.array(list(hist))
                    for j,den in enumerate([n,len(rows)*sum(hist.values())]):
                        panel[0,:,j]+=actual/den
                        panel[1:,:,j]+=x/den
                vals.append(100*panel)
            for t,p in zip(TASKS+['Mean8'],vals+[np.mean(vals,axis=0)]):
                for x in 'IF':
                    v=p[:,cols.index('RT')]-p[:,cols.index('R'+start)]-p[:,cols.index(x+'T')]+p[:,cols.index(x+start)]
                    row=target.pop((s,t,start,x))
                    for j,key in enumerate(('acc','mr')):
                        close([v[0,j],*np.percentile(v[1:,j],[2.5,97.5])],numeric(row,key,key+'_lo',key+'_hi'))
            print('Checked',s,start,'interactions.')
    assert not target
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    structural()
    construction()
    interactions()
    print('PASS aggregate controls, geometric examples and paired interaction intervals')

