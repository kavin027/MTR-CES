"""Reconstruct the sequential segment and its union with the edges on frozen ACID supports.
python -B acid_paths.py CACHE_DIR OWN_DIR FULL_PRED_NPZ CAP10_PRED_NPZ PRIVATE_SCRATCH
The only public output is acid_paths.csv (aggregated binary outcomes by intent).
"""
from pathlib import Path
from collections import Counter
import json, csv, hashlib, os, sys
import numpy as np
assert __debug__
P=Path(__file__).resolve().parent
A,O,F,C,tmp=map(Path, sys.argv[1:])
tmp.mkdir(exist_ok=True,parents=True)
for k in ('TMP','TEMP','TMPDIR','NUMBA_CACHE_DIR'):os.environ[k]=str(tmp)
sel=P.parent/'selection'
sys.path.insert(0,str(sel/'acid_pools'))
from readouts import guarded, coordinate_scores,segment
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
def fixed(x,q,ds,w):
    # Only registered pairs on a frozen support are needed. Preserve the blocked dot product.
    L=np.full((len(x),len(x)),-1.)
    scores=np.empty((len(q),3,3))
    for i in range(len(q)):
        d=ds[i]
        for slot in range(3):
            a,b,c=np.int64(w[slot,i,0]),np.int64(w[slot,i,1]),np.int64(w[slot,i,2])
            if b<0 or b==a:b,c=c,-1
            if b<0 or b==a:
                e=s=d[a]
            else:
                for u,v in ((a,b),(a,c),(b,c)):
                    if v<0 or u==v or L[u,v]>=0:continue
                    sums=np.zeros(8)
                    for p in range(0,x.shape[1],8):
                        for h in range(8):sums[h]+=x[u,p+h]*x[v,p+h]
                    total=0.
                    for h in range(8):total+=sums[h]
                    L[u,v]=L[v,u]=max(0.,2.-2.*total)
                ab,t=segment(d[a],d[b],L[a,b])
                if c<0 or c==a or c==b:e=s=ab
                elif guarded(L[a,b],L[a,c],L[b,c]):
                    e,s,_=coordinate_scores(x,q[i],a,b,c)
                else:
                    e=min(ab,segment(d[a],d[c],L[a,c])[0],segment(d[b],d[c],L[b,c])[0])
                    vlen=(1-t)*L[a,c]+t*L[b,c]-t*(1-t)*L[a,b]
                    s=segment(ab,d[c],vlen)[0]
            scores[i,slot,0]=e
            scores[i,slot,1]=s
            scores[i,slot,2]=min(e,s)
    return scores
# Class order across selectors is N, R, F. The final argmin must follow the
# within-intent minimum in H; comparing the correctness of E and S would leak labels.
names=[x+y for x in 'NRF' for y in 'ESHT']
panels=[]
for setting,ns in (('full',np.diff(cuts)),('cap10',sizes)):
    with np.load(O/(setting+'-own.npz')) as z: W=z['supports']; T=z['own'].T
    assert W.shape==(175,3,len(Q),3) and np.array_equal(W[:,0,:,0],W[:,2,:,0])
    assert hashlib.sha256(W.tobytes()).hexdigest()==expected[setting]
    with np.load(A/'blind'/('full.npz' if setting=='full' else 'start.npz')) as z:
        arch=z['sc'].argmin(1)
    with np.load(F if setting=='full' else C) as z:
        base=z['pred'][:,-1,[0,1,2,3,5,6]] if setting=='full' else z['pred']
        if setting=='cap10': assert list(z['methods'])==['NE','NT','RE','RT','FE','FT']
    assert np.array_equal(base[:,[1,3,5]],T) and np.array_equal(arch[:,[1,3]],T[:,1:])
    best=np.full((len(Q),3,3),np.inf); pred=np.full(best.shape,-1,dtype=np.int16)
    for i,(a,n) in enumerate(zip(cuts,ns)):
        assert W[i].min()>=-1 and W[i].max()<n and W[i,:,:,0].min()>=0
        values=fixed(v[a:a+n],Q,np.ascontiguousarray(D[:,a:a+n]),W[i])
        pred[values<best]=i
        np.minimum(best,values,out=best)
    assert np.isfinite(best).all() and pred.min()>=0
    assert np.array_equal(pred[:,:,0],base[:,[0,2,4]]), (setting,'edge prediction mismatch')
    assert np.array_equal(pred[:,2,1],arch[:,2]), (setting,'archived FW3 mismatch')
    assert np.array_equal(best[:,:,2],np.minimum(best[:,:,0],best[:,:,1]))
    out=np.concatenate([pred,T[:,:,None]],axis=2).reshape(len(Q),12)
    np.savez_compressed(tmp/(setting+'_paths.npz'),pred=out,methods=np.array(names))
    print('PASS',setting,'frozen supports, six E/T predictions and archived FW3. S vs H label differences',np.sum(pred[:,:,1]!=pred[:,:,2],axis=0),flush=True)
    panels.append((setting,out))
# Join reference intents only after both prediction matrices have been saved.
check(A/'private/gold.npy','bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5')
g=np.load(A/'private/gold.npy')
assert len(np.unique(g))==175
with (tmp/'acid_paths.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n'); w.writerow(['task','budget','label',*names,'n'])
    for setting,out in panels:
        hit=(out==g[:,None]).astype(int)
        print(setting,dict(zip(names,map(int,hit.sum(0)))))
        for key,n in sorted(Counter(map(tuple,np.column_stack([g,hit]))).items()):w.writerow(['ACID',setting,*key,n])

