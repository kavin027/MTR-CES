"""Optional rebuild of the ACID Full candidate-width control from authorized frozen caches.
Usage: python -B build_acid.py ACID_GEOMETRY_ROOT OLD_ACID_FULL_PRED_NPZ
Local inputs never enter the numerical aggregate package. Python 3.13, Numpy 2.2.1, Numba 0.65.0.
"""
from pathlib import Path
import hashlib, os, sys, csv, json
from collections import Counter
assert __debug__
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for key in ('TMPDIR','TMP','TEMP','NUMBA_CACHE_DIR'):os.environ[key]=str(P/'tmp')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from readouts import top, segment, guarded, coordinate_scores, face, njit
assert len(sys.argv)==3
A=Path(sys.argv[1])
ARCH=Path(sys.argv[2])
def verify(f,sha):
    with open(f,'rb') as g:assert hashlib.file_digest(g,'sha256').hexdigest()==sha,str(f)
def write(filename,rows):
    with (P/filename).open('w',encoding='utf-8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
verify(P/'readouts.py','ba3d31de2a8010254c8a9b6a2379d02a9e9491e2d02b91d7f3b722b003f533d3')
verify(A/'lock/split.npz','71fcd30cdf93eebb38e30fd21cb3d7ca758b6ddceabdba26262dc5583d3d7b84')
verify(A/'private/v.npy','aed1ee244691edf13b74691c245194f99682bf4001d4f44c54f6a861346fb55f')
verify(A/'private/inner.npy','70212da344185f9730237e592c7484869a7a4b8480b1d50b3c08537e14f10b03')
verify(A/'blind/full.npz','338bb5bfcd484a0676de60cde2c83787abb2f73e8d0cccbb2cb46e16767cb2f1')
verify(ARCH,'bbfe6c86ac8de5060b21cf501e09eae3e976600b7b53a76e8b8487307b23e9d2')
caps=(3,4,6,10)
@njit
def dist(X):
    # Match the archived ACID eight-lane inner product, including the reduction order.
    n,d=X.shape
    L=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            s=np.zeros(8)
            for k in range(0,d,8):
                for h in range(8):
                    s[h]+=X[i,k+h]*X[j,k+h]
            z=0.
            for h in range(8):z+=s[h]
            L[i,j]=L[j,i]=max(0.,2.-2.*z)
    return L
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
# Historical matched-pool scan for the dispersion control (mode 1) and cross-checks.
@njit
def historical_scan(d,L,mode,K,cert):
    # 0 nearest, 1 spread, 2 conditional, 3 FW, 4 continued Seq
    n=len(d);m=min(n,K)
    if n==1:return d[0],d[0],d[0],0.,1
    a=d.argmin()
    pool=np.arange(n)
    if m<n or mode==0:
        m=min(n,K)
        pool=np.zeros(m,np.int64);ds=np.full(m,np.inf)
        for r in range(n):top(r,d[r],pool,ds)
    best=np.inf;b=-1
    for i in pool:
        if i==a:continue
        z=d[i] if mode==0 else -L[a,i] if mode==1 else segment(d[a],d[i],L[a,i])[0]
        if z<best or (z==best and i<b):best=z;b=i
    R,t=segment(d[a],d[b],L[a,b])
    if n==2:return R,R,R,0.,1+int(t>0. and t<1.)
    first=second=0.;idx=-1
    c=-1;best=np.inf;Z=0.;s=0.
    for i in pool:
        if i==a or i==b:continue
        A=L[a,b];B=L[a,i];C=L[b,i]
        D=(1-t)*B+t*C-t*(1-t)*A
        J,v=segment(R,d[i],D)
        z=d[i] if mode==0 else -min(B,C) if mode==1 else J
        if z<best or (z==best and i<c):best=z;c=i;Z=J;s=v
        if cert:
            det=A*B-.25*(A+B-C)**2
            h=.5*(R+D-d[i])
            U=max(0.,R)
            if A>1e-12 and det>1e-12 and D>1e-12:
                m2=det/A
                val=0. if h<=0. else h*h/m2 if h<m2 else 2*h-m2
                U=min(U,max(0.,val)+1.e-10)
            if U>first:second=first;first=U;idx=i
            elif U>second:second=U
    B=min(R,segment(d[a],d[c],L[a,c])[0],segment(d[b],d[c],L[b,c])[0])
    T=min(R,face(d,L,a,b,c))
    cap=max(0.,(second if c==idx else first)-(R-T)) if cert else 0.
    return B,Z,T,cap,1+int(t>0 and t<1)+int(s>0 and s<1)
@njit
def run(X,Q,D,L):
    n,m=D.shape
    stats=np.zeros((5,8),np.int64)
    scores=np.empty((n,5,7));fs=np.empty(n)
    for r in range(n):
        d=D[r]
        idx=np.zeros(min(10,m),np.int64)
        vals=np.full(len(idx),np.inf)
        for v in range(m):top(v,d[v],idx,vals)
        a=idx[0]
        ne,_,nt=rescore(d,L,X,Q[r],a,idx[1],idx[2])
        for t in range(5):
            size=m if t==4 else min(m,caps[t])
            edge=np.inf;j=-1;alpha=0.
            for p in range(size):
                h=p if size==m else idx[p]
                if h==a:continue
                val,aa=segment(d[a],d[h],L[a,h])
                if val<edge or (val==edge and h<j):
                    edge,j,alpha=val,h,aa
            k=-1;vr=np.inf
            cross=alpha*(1.-alpha)*L[a,j]
            for p in range(size):
                h=p if size==m else idx[p]
                if h==a or h==j:continue
                ell=(1.-alpha)*L[a,h]+alpha*L[j,h]-cross
                val=segment(edge,d[h],ell)[0]
                if val<vr or (val==vr and h<k):
                    vr,k=val,h
            re,_,rt=rescore(d,L,X,Q[r],a,j,k)
            # Spread chooses its own second vertex farthest from a before maximizing the smaller separation.
            st=historical_scan(d,L,1,size,False)[2]
            alt_re,_,alt_rt,_,_=historical_scan(d,L,2,size,False)
            assert abs(alt_re-re)<1.e-10 and abs(alt_rt-rt)<1.e-10
            if t==0:
                alt_ne,_,alt_nt,_,_=historical_scan(d,L,0,3,False)
                assert abs(alt_ne-ne)<1.e-10 and abs(alt_nt-nt)<1.e-10
            b=-1;c=-1;score=d[a];prev=0.;first=-1
            for step in range(2):
                win=-1;key0=-np.inf;dist0=0.
                for p in range(size):
                    v=p if size==m else idx[p]
                    ell=L[a,v] if step==0 else (1.-prev)*L[a,v]+prev*L[first,v]-prev*(1.-prev)*L[a,first]
                    key=.5*(score+ell-d[v])
                    if key>key0 or (key==key0 and v<win):
                        key0=key;win=v;dist0=ell
                score,w=segment(score,d[win],dist0)
                if step==0:first=win;prev=w
                if w>0:
                    if step==0:b=win
                    else:c=win
            fe,s,ft=rescore(d,L,X,Q[r],a,b,c)
            if t==4:fs[r]=s
            count=1+int(b>=0 and b!=a)+int(c>=0 and c!=a and c!=b)
            stats[t,0]+=1
            stats[t,1+count]+=1
            stats[t,5]+=int(b<0 or c<0)
            stats[t,6]+=int((b>=0 and b==a) or (c>=0 and (c==a or c==b)))
            stats[t,7]+=int(count<3)
            scores[r,t,:]=ne,nt,re,rt,st,fe,ft
    return scores,fs,stats
with np.load(A/'lock/split.npz') as r:cuts=r['cuts']
v=np.load(A/'private/v.npy',mmap_mode='r')
D=np.load(A/'private/inner.npy',mmap_mode='r')
Q=v[cuts[-1]:]
with np.load(A/'blind/full.npz') as r:old=r['sc'][:,:,1:]
assert len(cuts)==176 and len(Q)==11042 and D.shape==(11042,11130) and np.diff(cuts).min()>=3
best=np.full((len(Q),5,7),np.inf)
pred=np.zeros(best.shape,np.int16);stats=np.zeros((5,8),np.int64)
err=np.zeros(3)
for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
    X=v[a:b];L=dist(X)
    scores,fs,st=run(X,Q,np.ascontiguousarray(D[:,a:b]),L)
    z=np.column_stack([scores[:,-1,3],fs,scores[:,-1,6]])
    err=np.maximum(err,np.abs(z-old[:,i]).max(0))
    assert (err<=1.e-10).all(),(i,err)
    pred[scores<best]=i;np.minimum(scores,best,out=best);stats+=st
    if (i+1)%25==0:print('verified',i+1,err,flush=True)
assert np.isfinite(best).all()
with np.load(ARCH) as f:
    methods=list(f['methods']);oldpred=f['pred']
def check(method,new):
    assert np.array_equal(oldpred[:,methods.index(method)],new),method
for k,method in [(1,'Near3'),(2,'Edge'),(3,'CES'),(6,'FT')]:check(method,pred[:,-1,k])
check('FW3',old[:,:,1].argmin(1))
for j,k in [(0,3),(2,6)]:assert np.array_equal(old[:,:,j].argmin(1),pred[:,-1,k])
verify(A/'private/gold.npy','bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5')
gold=np.load(A/'private/gold.npy')
np.savez_compressed(P/'tmp/private_predictions.npz',pred=pred)
assert len(np.unique(gold))==175
task='ACID'
patterns=[];audit=[];changes=[];width=[];counts=[]
keys='NE NT RE RT ST FE FT'.split()
for j,K in enumerate((*caps,'all')):
    if j<4:width.append(dict(task=task,K=K,class_count=175,already_full=int((np.diff(cuts)<=K).sum()),queries=len(Q)))
    corr=(pred[:,j,:]==gold[:,None]).astype(int)
    diff=(pred[:,j,3]!=pred[:,j,6]).astype(int)
    for pat,nn in sorted(Counter(map(tuple,np.column_stack((gold,corr,diff)))).items()):
        patterns.append(dict(task=task,K=K,**dict(zip(['stratum',*keys,'different'],pat)),n=nn))
    audit.append(dict(task=task,K=K,n=len(Q),**dict(zip('comparisons reused one two three skipped repeat short_despite_pool'.split(),stats[j]))))
    sums=dict(zip(keys,corr.sum(0)))
    counts.append(dict(task=task,K=K,n=len(Q),**{k:sums[k] for k in 'NE NT RE RT FE FT ST'.split()},fix=int((corr[:,3]>corr[:,6]).sum()),loss=int((corr[:,3]<corr[:,6]).sum())))
    print(counts[-1], 'diff',diff.sum(), flush=True)
corr=np.column_stack([pred[:,j,k]==gold for j in (3,4) for k in (2,3,5,6)]).astype(int)
for pat,nn in sorted(Counter(map(tuple,np.column_stack((gold,corr)))).items()):
    changes.append(dict(task=task,**dict(zip('stratum RE10 RT10 FE10 FT10 RE RT FE FT'.split(),pat)),n=nn))
write('patterns.csv',patterns);write('audit.csv',audit);write('changes.csv',changes);write('width.csv',width);write('by_catalog.csv',counts)
(P/'checks.json').write_text(json.dumps(dict(queries=len(Q),intents=175,verified_predictions=['Near3','Edge','CES','FT','FW3 (archive against original full scores)'],unrestricted_max_abs_score_error=dict(zip(['CES','FW3','FT'],err)),visits_per_width=len(Q)*175),indent=2)+'\n')

