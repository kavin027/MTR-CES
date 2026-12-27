"""Extend the historical 14 panels by ACID Full and Cap-10. Requires private cached inputs.
Usage: python -B acid.py CACHE_DIR FROZEN_NEAR3_FILE
CACHE_DIR contains lock/, blind/, frozen.json and private/ as in the ACID verification run.
FROZEN_NEAR3_FILE is the original CSV with task,budget,id,gold,Near3,CES. Only ACID rows are read.
Run in a new writable working folder. Publish only assignments and checks, never private intermediates.
"""
import os, sys, json, csv, hashlib, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
TMP=HERE/'tmp'
TMP.mkdir(exist_ok=True)
for k in ('TMP','TEMP','TMPDIR','NUMBA_CACHE_DIR'): os.environ[k]=str(TMP)
for k in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from numba import njit
assert __debug__
NREP=100

# Historical group cycling and fixed-support refit.
def generators(panel,kind):
    return [np.random.Generator(np.random.PCG64(np.random.SeedSequence([1729,panel,kind,r]))) for r in range(NREP)]


def cycle(group,streams):
    """Sort inside each group on independent random keys, then follow a cycle."""
    idx=np.argsort(group,kind='stable')
    keys=np.stack([s.random(len(group)) for s in streams])
    g=group[idx]
    starts=np.r_[0,np.flatnonzero(g[:-1]!=g[1:])+1]
    ends=np.r_[starts[1:],len(g)]
    # Generate keys in group order, then order by (group id, random key).
    order=idx[np.lexsort((keys,np.broadcast_to(g,keys.shape)),axis=-1)]
    nxt=np.arange(1,len(g)+1)
    nxt[ends-1]=starts
    donor=np.empty(order.shape,dtype='<i4')
    np.put_along_axis(donor,order,order[:,nxt],axis=1)
    eligible=int((ends-starts>1)@(ends-starts))
    # Both order and nxt are permutations. Every original triple occurs once.
    assert (group[donor]==group).all()
    assert np.all((donor!=np.arange(len(g))).sum(axis=1)==eligible)
    return donor,eligible

GUARD=1.e-12
REL_GUARD=1.e-8
THIN=1.e-4
EPS=np.finfo(np.float64).eps

@njit
def guarded(A,B,C):
    cross=.5*(A+B-C)
    return min(A,B,C)<=GUARD or A*B-cross*cross<=max(GUARD,REL_GUARD*(A+B)**2)

@njit
def _inner(x,y):
    total=0.
    for i in range(len(x)):
        total+=x[i]*y[i]
    return total

@njit
def _edge_residual(r,u):
    # r=q-a, u=b-a. Evaluate a feasible residual instead of subtracting gains.
    A=_inner(u,u)
    t=min(1.,max(0.,_inner(r,u)/A)) if A>0. else 0.
    return r-t*u,t

@njit
def coordinate_scores(x,q,i,j,k):
    """Edge, sequential and filled scores on one fixed ordered triple."""
    r=q-x[i]
    u=x[j]-x[i]
    v=x[k]-x[i]
    ab,t=_edge_residual(r,u)
    av,_=_edge_residual(r,v)
    bv,_=_edge_residual(q-x[j],x[k]-x[j])
    seq,_=_edge_residual(ab,v-t*u)
    E=min(_inner(ab,ab),_inner(av,av),_inner(bv,bv))
    S=_inner(seq,seq)
    T=min(E,S)
    # QR on the displacement vectors. Reorthogonalize the second direction,
    # so a small altitude need not be recovered by subtracting Gram products.
    A=_inner(u,u)
    if A>0.:
        alpha=_inner(u,v)/A
        n=v-alpha*u
        fix=_inner(u,n)/A
        n-=fix*u
        alpha+=fix
        m=_inner(n,n)
        trace=A+_inner(v,v)
        if min(A,m)>(len(q)*EPS)**2*trace:
            w=_inner(n,r)/m
            z=_inner(u,r)/A-alpha*w
            if w>=0. and z>=0. and w+z<=1.:
                residual=r-z*u-w*v
                T=min(T,_inner(residual,residual))
    return E,S,T

@njit
def segment(x,y,l):
    t=min(1.,max(0.,(x-y+l)/(2*l))) if l>1e-15 else 0.
    return (1-t)*x+t*y-t*(1-t)*l,t
@njit
def face(b,L,i,j,k,X=None,q=None):
    x,y,z=b[i],b[j],b[k];u,v,bc=L[i,j],L[i,k],L[j,k]
    if X is not None and q is not None and guarded(u,v,bc):
        return coordinate_scores(X,q,i,j,k)[2]
    best=min(segment(x,y,u)[0],segment(x,z,v)[0],segment(y,z,bc)[0])
    cross=(u+v-bc)/2.;det=u*v-cross*cross
    # Distance-only callers can still resolve small well-shaped faces.
    # They may not certify a guarded selection without its coordinates.
    if det>64.*EPS*(u+v)**2:
        h=(x-y+u)/2.;g=(x-z+v)/2.
        a=(v*h-cross*g)/det;w=(u*g-cross*h)/det
        if a>=0. and w>=0. and a+w<=1.:
            value=x-a*h-w*g
            if det<=THIN*(u+v)**2:
                # The reduced expression assumes exact normal equations.
                # Evaluate the feasible quadratic when the weights are
                # sensitive, so their first-order errors cancel.
                p=1.-a-w
                value=p*x+a*y+w*z-p*a*u-p*w*v-a*w*bc
            best=min(best,value)
    return best

@njit
def rescore(d,L,X,q,i,j,k):
    if j<0 or j==i:
        if k<0 or k==i:return d[i],d[i],d[i]
        j=k;k=-1
    r,t=segment(d[i],d[j],L[i,j])
    if k<0 or k==i or k==j:return r,r,r
    if guarded(L[i,j],L[i,k],L[j,k]):return coordinate_scores(X,q,i,j,k)
    ell=(1-t)*L[i,k]+t*L[j,k]-t*(1-t)*L[i,j]
    s=segment(r,d[k],ell)[0]
    e=min(r,segment(d[i],d[k],L[i,k])[0],segment(d[j],d[k],L[j,k])[0])
    return e,s,min(r,face(d,L,i,j,k,X,q))

def support_key(W):
    # Remove absent entries and repeated vertices when measuring change
    # of the *set*. Padded storage and multiplicity remain intact for fits.
    v=W.astype('i8')
    v[:,2][(v[:,2]==v[:,0])|(v[:,2]==v[:,1])]=-1
    v[:,1][v[:,1]==v[:,0]]=-1
    return np.sort(v+1,axis=1)@np.array([2**32,2**16,1])
def statistics(task,budget,method,own,swap,gold,cells,eligible,changed,exposed):
    n=len(gold);freq=np.bincount(gold)
    wt=100/(freq[gold]*np.count_nonzero(freq))
    yes=(own==gold); ctrl=(swap==gold)
    counts=np.column_stack([ctrl.sum(1),(~ctrl&yes).sum(1),(ctrl&~yes).sum(1),(swap!=own).sum(1),
                            changed,exposed])
    assert np.all(yes.sum()-counts[:,0]==counts[:,1]-counts[:,2])
    mr=ctrl@wt
    return [dict(task=task,budget=budget,method=method,rep=r,n=n,cells=cells,eligible=int(eligible),
                 own=int(yes.sum()),ownMR=float(yes@wt),swapMR=float(mr[r]),
                 **dict(zip(('swap','fix','loss','switch','changed','exposed'),map(int,counts[r]))))
            for r in range(NREP)]

def dump(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

@njit
def registry_dist(X):
    # Preserve the eight-stripe summation in the archived ACID scorer.
    n=len(X); L=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            a=np.zeros(8)
            for p in range(0,X.shape[1],8):
                for h in range(8):a[h]+=X[i,p+h]*X[j,p+h]
            z=0.
            for h in range(8):z+=a[h]
            L[i,j]=L[j,i]=max(0.,2.-2.*z)
    return L

@njit
def recover(D,L,X,Q,near):
    n,m=D.shape
    W=np.full((3,n,3),-1,np.int32)
    sc=np.empty((3,n))
    for u in range(n):
        d=D[u];a=near[u,0]
        for p in range(3):W[0,u,p]=near[u,p]
        # MTR-CES
        edge=np.inf;b=-1;t=0.
        for j in range(m):
            if j==a: continue
            e,h=segment(d[a],d[j],L[a,j])
            if e<edge:edge,b,t=e,j,h
        best=np.inf;c=-1;K=t*(1-t)*L[a,b]
        for j in range(m):
            if j==a or j==b:continue
            ell=(1.-t)*L[a,j]+t*L[b,j]-K
            v=segment(edge,d[j],ell)[0]
            if v<best:best,c=v,j
        W[1,u,0]=a;W[1,u,1]=b;W[1,u,2]=c
        # Actual FW3 supports, preserving repeats and zero-step markers.
        W[2,u,0]=a;ellv=L[a].copy();score=d[a]
        for p in range(2):
            top=-np.inf;b=-1
            for j in range(m):
                key=(score+ellv[j]-d[j])*.5
                if key>top:top,b=key,j
            r=ellv[b]
            score,t=segment(score,d[b],r)
            if t>0:W[2,u,p+1]=b
            if p==0:
                for j in range(m):ellv[j]=(1.-t)*ellv[j]+t*L[b,j]-t*(1.-t)*r
        for h in range(3):
            i,j,k=W[h,u]
            sc[h,u]=rescore(d,L,X,Q[u],i,j,k)[2]
    return W,sc

@njit
def assign(Q,X,D,L,W,donors,cl,low,pred,key,own,changed,exposed):
    for r in range(len(donors)):
        for i in range(len(Q)):
            j=donors[r,i]
            if key[j]!=key[i]:
                changed[r]+=1
                if own[i]==cl: exposed[r]+=1
            a,b,c=W[j]
            score=rescore(D[i],L,X,Q[i],a,b,c)[2]
            if score<low[r,i]:
                low[r,i]=score
                pred[r,i]=cl

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readjs(path):return json.loads(path.read_text())
def prepare(base,nearfile):
    checks=readjs(base/'blind/predictions.json')['files']
    for file in ('blind/full.npz','blind/start.npz','lock/features.json','frozen.json','lock/inner.sha256'):
        assert checks[file]==sha(base/file)
    assert readjs(base/'lock/features.json')['v']==sha(base/'private/v.npy')
    assert readjs(base/'frozen.json')['files']['lock/split.npz']==sha(base/'lock/split.npz')
    assert (base/'lock/inner.sha256').read_text().strip()==sha(base/'private/inner.npy')
    assert readjs(base/'frozen.json')['restricted']['private/gold.npy']==sha(base/'private/gold.npy')
    f=np.load(base/'lock/split.npz')
    cuts,start=f['cuts'],f['start']
    v=np.load(base/'private/v.npy');q=v[cuts[-1]:];x=v[:cuts[-1]]
    D=np.load(base/'private/inner.npy',mmap_mode='r')
    gold=np.load(base/'private/gold.npy')
    with nearfile.open('r',encoding='utf-8-sig',newline='') as src:
        near=[h for h in csv.DictReader(src) if h['task']=='ACID']
    assert q.shape==(11042,768) and len(cuts)==176 and np.array_equal(np.minimum(10,np.diff(cuts)),start)
    return cuts,start,x,q,D,gold,near

def own_panel(base,data,setting):
    cuts,start,x,q,D,gold,near=data
    n,nc=len(q),len(cuts)-1
    sizes=np.diff(cuts) if setting=='full' else start
    orig=np.load(base/('blind/full.npz' if setting=='full' else 'blind/start.npz'))['sc']
    supports=np.empty((nc,3,n,3),np.int32)
    scores=np.empty((3,n,nc))
    for cl,(off,m) in enumerate(zip(cuts,sizes)):
        X=x[off:off+m];L=registry_dist(X)
        ds=np.ascontiguousarray(D[:,off:off+m])
        NN=np.ascontiguousarray(np.argsort(ds,axis=1,kind='stable')[:,:3])
        supports[cl],scores[:,:,cl]=recover(ds,L,X,q,NN)
        assert np.array_equal(supports[cl,:,:,0],np.broadcast_to(NN[:,0],(3,n)))
    own=scores.argmin(2);err=np.max(np.abs(scores[1:]-orig[:,:,[1,3]].transpose(2,0,1)),axis=(1,2))
    sel=[[int(r[h]) for h in ('id','gold','Near3','CES')] for r in near if r['budget']==setting]
    print(setting,'max score differences',err,'correct predictions NT RT FT',(own==gold).sum(1),flush=True)
    assert np.array_equal(np.array(sel).T,np.array([np.arange(n),gold,own[0],own[1]]))
    assert np.array_equal(own[1:],orig[:,:,[1,3]].argmin(1).T)
    assert max(err)<1.e-10
    np.savez_compressed(TMP/(setting+'-own.npz'),own=own,gold=gold,err=err,supports=supports)
    W=supports[:,2]
    a,b,c=W.transpose(2,0,1)
    nv=1+((b>=0)&(b!=a)).astype(int)+((c>=0)&(c!=a)&(c!=b)).astype(int)
    chk=dict(task='ACID',budget=setting,n=n,cells=n*nc,one=int((nv==1).sum()),two=int((nv==2).sum()),incomplete=int((c<0).sum()),repeat=int(((c>=0)&(nv<3)).sum()),input_check='match',donor_check='shared',prediction_check='match',max_replay_error=float(max(err)))
    return sizes,supports,own,chk

def shuffle(data,setting,index,cache):
    cuts,start,x,q,D,gold,near=data
    n,nc=len(q),len(cuts)-1
    sizes,W,own,chk=cache
    pred=np.full((5,NREP,n),255,np.uint8)
    low=np.full(pred.shape,np.inf)
    changed=np.zeros((5,NREP),'i8');exposed=np.zeros_like(changed)
    eligible=np.zeros(5,'i8')
    streams=[generators(index,k) for k in (0,1,1)]
    hashes=[hashlib.sha256() for _ in streams]
    timer=time.time()
    for cl,(off,m) in enumerate(zip(cuts,sizes)):
        X=x[off:off+m];L=registry_dist(X)
        ds=np.ascontiguousarray(D[:,off:off+m])
        keys=[support_key(w) for w in W[cl]]
        for k in (0,1,2):
            w=W[cl,k]
            group=w[:,0] if k==0 else w[:,0].astype('i8')*65536+w[:,1]
            donor,num=cycle(group,streams[k])
            hashes[k].update(donor.tobytes())
            for h in ((0,1,2) if k==0 else (k,)):
                j=h if k==0 else k+2
                eligible[j]+=num
                assign(q,X,ds,L,W[cl,h],donor,cl,low[j],pred[j],keys[h],own[h],changed[j],exposed[j])
        if cl%20==0:print(setting,cl+1,'/',nc,'time',round(time.time()-timer,1),flush=True)
    assert np.isfinite(low).all() and pred.max()<nc
    assert (exposed<=changed).all() and (changed<=eligible[:,None]).all()
    rec=[]
    for i,(h,method) in enumerate(zip((0,1,2,1,2),('NT','RT','FT','pair-RT','pair-FT'))):
        rec+=statistics('ACID',setting,method,own[h],pred[i],gold,n*nc,eligible[i],changed[i],exposed[i])
    np.savez_compressed(TMP/(setting+'-swaps.npz'),own=own,swaps=pred)
    dump(TMP/(setting+'-rep.csv'),rec)
    meta=dict(panel=index,setting=setting,donor_sha256=[h.hexdigest() for h in hashes],support_sha256=hashlib.sha256(W.tobytes()).hexdigest())
    print(meta,flush=True)
    return rec,meta

if __name__=='__main__':
    base,nearfile=map(Path,sys.argv[1:3])
    data=prepare(base,nearfile)
    panels=['full','cap10']
    cache=[own_panel(base,data,h) for h in panels]
    dump(HERE/'acid_checks.csv',[v[-1] for v in cache])
    if '--check' in sys.argv:sys.exit()
    rec=[];meta=[]
    for idx,h in enumerate(panels):
        rows,checks=shuffle(data,h,14+idx,cache[idx]);rec+=rows;meta.append(checks)
    dump(HERE/'acid_assignments.csv',rec)
    (HERE/'acid_donors.json').write_text(json.dumps(meta,indent=2))

