"""Optional private reconstruction of Table 12.
python -B build.py OLD_ROOT ACID_ROOT SUPPORT_DIR ACID_PATHS_DIR SCRATCH
The first input includes the archived base predictions and revision49/pools.
Only the two aggregate CSVs are for public replay.
"""
from pathlib import Path
from collections import Counter
import json, csv, hashlib, os, sys
import numpy as np
assert __debug__
P=Path(__file__).resolve().parent
OLD,A,O,V,tmp=map(Path, sys.argv[1:])
tmp.mkdir(exist_ok=True,parents=True)
for k in ('TMP','TEMP','TMPDIR','NUMBA_CACHE_DIR'):os.environ[k]=str(tmp)
sel=P.parent/'selection'
sys.path.insert(0,str(sel/'acid_pools'))
from readouts import face,segment
from numba import njit
def check(p,h):
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
for p,h in [
    ('lock/split.npz','71fcd30cdf93eebb38e30fd21cb3d7ca758b6ddceabdba26262dc5583d3d7b84'),
    ('private/v.npy','aed1ee244691edf13b74691c245194f99682bf4001d4f44c54f6a861346fb55f'),
    ('private/inner.npy','70212da344185f9730237e592c7484869a7a4b8480b1d50b3c08537e14f10b03'),
    ('blind/start.npz','fb67d27df163291f554eb7512ca6db6f7c292656fe69d7b22a08e8f39ca621cc')]:
    check(A/p,h)
check(A/'blind/full.npz','338bb5bfcd484a0676de60cde2c83787abb2f73e8d0cccbb2cb46e16767cb2f1')
check(sel/'acid_pools/readouts.py','ba3d31de2a8010254c8a9b6a2379d02a9e9491e2d02b91d7f3b722b003f533d3')
expected={d['setting']:d['support_sha256'] for d in json.loads((sel/'acid_shuffle/acid_donors.json').read_text())}
with np.load(A/'lock/split.npz') as z:cuts=z['cuts']; sizes=z['start']
assert np.array_equal(sizes,np.minimum(np.diff(cuts),10)) and sizes.sum()==1576 and cuts[-1]==11130
v=np.load(A/'private/v.npy',mmap_mode='r')
Q=v[cuts[-1]:];D=np.load(A/'private/inner.npy',mmap_mode='r')
assert D.shape==(11042,11130) and Q.shape==(11042,768)
@njit
def length(x):
    # Frozen registration convention. Each successive block has 8 coordinates.
    L=np.zeros((len(x),len(x)))
    for i in range(len(x)):
        for j in range(i):
            p=np.zeros(8)
            for k in range(0,x.shape[1],8):
                for u in range(8):p[u]+=x[i,k+u]*x[j,k+u]
            z=0.
            for u in range(8):z+=p[u]
            L[i,j]=L[j,i]=max(0.,2.-2.*z)
    return L
@njit
def tied(x,qs,ds,w):
    L=length(x)
    out=np.empty((len(qs),7))
    multiplicity=np.zeros(len(qs),np.int32)
    for i,d in enumerate(ds):
        a,b,c=w[i]
        assert len(d)>=3 and min(a,b,c)>=0 and a!=b and a!=c and b!=c and a==d.argmin()
        ab,t=segment(d[a],d[b],L[a,b])
        best=bs=np.inf
        bh=-np.inf
        first=last=raw=y=-1
        best_any=np.inf
        idx=-1
        for v in range(len(d)):
            if v==a or v==b:continue
            av=segment(d[a],d[v],L[a,v])[0]
            bv=segment(d[b],d[v],L[b,v])[0]
            assert av>=ab
            ed=min(ab,av,bv)
            ell=(1.-t)*L[a,v]+t*L[b,v]-t*(1.-t)*L[a,b]
            s=segment(ab,d[v],ell)[0]
            h=(ab+ell-d[v])*.5
            if s<best_any:best_any=s;idx=v
            if v==c:out[i,5]=ed
            if ed<best:
                best=ed;first=v;bs=np.inf;bh=-np.inf
                multiplicity[i]=0
            if ed==best:
                multiplicity[i]+=1;last=v
                if s<bs:bs=s;y=v
                if h>bh:bh=h;raw=v
        if bs>=ab:
            assert y==first
            raw=first
        assert idx==c and (best==out[i,5])==(y==c)
        out[i,0]=best
        # All four alternatives have the same edge score for every intent.
        ids=np.array([first,last,raw,y,c],dtype=np.int64)
        for j in range(5):
            v=ids[j]
            e=min(ab,segment(d[a],d[v],L[a,v])[0],segment(d[b],d[v],L[b,v])[0])
            if j<4:assert e==best
            out[i,j+1 if j<4 else 6]=min(e,face(d,L,a,b,v,x,qs[i]))
    return out,multiplicity
panels=[]
for setting,ns in (('full',np.diff(cuts)),('cap10',sizes)):
    with np.load(O/(setting+'-own.npz')) as z: W=z['supports']; T=z['own'].T
    assert W.shape==(175,3,len(Q),3) and hashlib.sha256(W.tobytes()).hexdigest()==expected[setting]
    with np.load(V/(setting+'_paths.npz')) as z:
        names=list(z['methods']);prev=z['pred']
    p=np.zeros((len(Q),7),np.int16)
    best=np.full(p.shape,np.inf)
    mult=np.zeros((len(Q),len(ns)),np.int32)
    for i,(off,n) in enumerate(zip(cuts,ns)):
        sc,mult[:,i]=tied(v[off:off+n],Q,np.ascontiguousarray(D[:,off:off+n]),W[i,1])
        p[sc<best]=i
        np.minimum(sc,best,out=best)
    assert np.isfinite(best).all()
    assert np.array_equal(p[:,6],T[:,1]) and np.array_equal(p[:,5:7],prev[:,[names.index('RE'),names.index('RT')]])
    np.savez_compressed(tmp/('ACID-'+setting+'.npz'),pred=p,multiplicity=mult)
    panels.append(('ACID',setting,p,mult,ns))
    print('PASS ACID',setting,'CES supports, edge and triangle winners',len(Q),flush=True)
check(A/'private/gold.npy','bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5')
gold=np.load(A/'private/gold.npy')
panels=[(*z,gold) for z in panels]
B=OLD/'tmp/recheck/base'
for task in 'BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS'.split():
    for setting in ('full','cap10'):
        filename=task+'-'+setting+'.npz'
        with np.load(B/'cross20/rows'/filename) as z:
            g=z['gold'];old=z['pred']; mult=z['multiplicity'][:,:,0];ns=z['sizes'];ch=z['chosen']
            assert list(z['cells'])==[i+j for i in 'ESTX' for j in 'EST']
        with np.load(B/'cross20/tie'/filename) as z:y=z['YT'];idx=z['Y']
        with np.load(OLD/'revision49/pools'/filename) as z:raw=z['raw'];diag=z['diag']
        assert np.array_equal(old[:,0],old[:,9])
        assert np.array_equal(diag[:,:,5],idx!=ch[:,:,2]) and np.array_equal(diag[:,:,7],idx!=ch[:,:,3])
        assert np.all((ch[:,:,2]==ch[:,:,5])==(mult<=1))
        panels.append((task,setting,np.column_stack([old[:,0],old[:,2],old[:,11],raw,y,old[:,3],old[:,5]]),mult,ns,g))
for task,s,p,m,ns,g in panels:
    mate=next(z for z in panels if z[0]==task and z[1]!=s)
    assert np.array_equal(g,mate[-1]) and len(g)==len(p)==len(m)
    assert np.array_equal(np.minimum(mate[4],10),ns) if s=='cap10' else True
    assert (p>=0).all() and (p<len(ns)).all() and (m[:,ns>=3]>=1).all() and (m<=np.maximum(0,ns-2)).all()
with (tmp/'patterns.csv').open('w',encoding='utf8',newline='') as f,(tmp/'pools.csv').open('w',encoding='utf8',newline='') as ff:
    w=csv.writer(f,lineterminator='\n'); w.writerow('task setting label edge first last raw Y RE RT n'.split())
    q=csv.writer(ff,lineterminator='\n');q.writerow('task setting intents requests total any_candidate multiple_candidates tied all_tied'.split())
    for task,s,p,m,ns,g in panels:
        hit=(p==g[:,None]).astype(int)
        for key,n in sorted(Counter(map(tuple,np.column_stack([g,hit]))).items()):w.writerow([task,s,*key,n])
        q.writerow([task,s,len(ns),len(g),m.size,len(g)*sum(ns>=3),len(g)*sum(ns>=4),int((m>=2).sum()),int(((ns>=4)&(m==ns-2)).sum())])
        print(task,s,hit.sum(0))

