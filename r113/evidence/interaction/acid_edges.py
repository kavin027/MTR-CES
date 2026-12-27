"""Optional ACID Cap-10 edge replay on private inputs. No model, training or search.
python -B acid_edges.py CACHE_DIR CAP10_OWN_NPZ PRIOR_QUERIES_CSV PRIVATE_SCRATCH
Keep scratch private. Only acid_cap.csv and the checks are aggregate data.
"""
from pathlib import Path
from collections import Counter
import json, csv, hashlib, os, sys
import numpy as np
assert __debug__
P=Path(__file__).resolve().parent
A,O,R,tmp=map(Path, sys.argv[1:])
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
check(R,'7ff81c7aec0013bb8fe52bbef2cbe1242ed85f22ca2cf904d231a44f9856230e')
check(sel/'acid_pools/readouts.py','ba3d31de2a8010254c8a9b6a2379d02a9e9491e2d02b91d7f3b722b003f533d3')
with np.load(O) as z: W=z['supports']; own=z['own']
assert W.shape==(175,3,11042,3) and own.shape==(3,11042)
expected=next(x for x in json.loads((sel/'acid_shuffle/acid_donors.json').read_text()) if x['setting']=='cap10')
assert hashlib.sha256(W.tobytes()).hexdigest()==expected['support_sha256']
with np.load(A/'lock/split.npz') as z:cuts=z['cuts']; sizes=z['start']
assert np.array_equal(sizes,np.minimum(np.diff(cuts),10)) and sizes.min()==5 and sizes.sum()==1576
v=np.load(A/'private/v.npy',mmap_mode='r')
Q=v[cuts[-1]:];D=np.load(A/'private/inner.npy',mmap_mode='r')
assert D.shape==(11042,11130) and Q.shape==(11042,768)
with np.load(A/'blind/start.npz') as z: arch=z['sc'].argmin(1)
assert np.array_equal(arch[:,[1,3]],own[1:].T)
with R.open(encoding='utf8',newline='') as f:
    old=np.array([[int(r[k]) for k in ('id','Near3','CES','FT','FW3','Edge')] for r in csv.DictReader(f)
         if r['task']=='ACID' and r['budget']=='cap10'])
assert np.array_equal(old[:,:5],np.column_stack((np.arange(len(Q)),own.T,arch[:,2])))
@njit
def edges(x,q,ds,w):
    # Same blocked inner product as registration. Repeated/absent slots are not filled.
    L=np.zeros((len(x),len(x)))
    for i in range(len(x)):
        for j in range(i):
            a=np.zeros(8)
            for p in range(0,x.shape[1],8):
                for h in range(8):a[h]+=x[i,p+h]*x[j,p+h]
            s=0.
            for h in range(8):s+=a[h]
            L[i,j]=L[j,i]=max(0.,2.-2.*s)
    dist=np.empty((len(q),2))
    for i in range(len(q)):
        d=ds[i]
        for slot in range(2):
            a,b,c=w[2*slot,i]
            if b<0 or b==a:
                b,c=c,-1
            if b<0 or b==a: dist[i,slot]=d[a]
            elif c<0 or c==a or c==b: dist[i,slot]=segment(d[a],d[b],L[a,b])[0]
            elif guarded(L[a,b],L[a,c],L[b,c]):dist[i,slot]=coordinate_scores(x,q[i],a,b,c)[0]
            else:
                dist[i,slot]=min(segment(d[a],d[b],L[a,b])[0],segment(d[a],d[c],L[a,c])[0],
                                segment(d[b],d[c],L[b,c])[0])
    return dist
# NE is needed at request level for pairing. Original NE was archived as a marginal table.
# RE, RT, NT and FT are read from the previous predictions. No labels enter edge scores.
best=np.full((len(Q),2),np.inf); pred=np.full((len(Q),2),-1,dtype=np.int16)
for i,(a,n) in enumerate(zip(cuts,sizes)):
    assert W[i].min()>=-1 and W[i].max()<n and W[i,:,:,0].min()>=0
    vals=edges(v[a:a+n],Q,np.ascontiguousarray(D[:,a:a+n]),W[i])
    pred[vals<best]=i
    np.minimum(best,vals,out=best)
assert np.isfinite(best).all() and pred.min()>=0
out=np.column_stack([pred[:,0],own[0],old[:,5],own[1],pred[:,1],own[2]])
names='NE NT RE RT FE FT'.split()
np.savez_compressed(tmp/'cap10_pred.npz',pred=out,methods=np.array(names))
check(A/'private/gold.npy','bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5')
g=np.load(A/'private/gold.npy')
with np.load(O) as z:assert np.array_equal(g,z['gold'])
assert len(np.unique(g))==175
hit=(out==g[:,None]).astype(int)
ref=Counter()
with (P.parent/'competition/acid.csv').open() as f:
    for r in csv.DictReader(f):
        if r['budget']=='cap10': ref[tuple(int(r[k]) for k in names[:4])]+=int(r['n'])
assert Counter(map(tuple,hit[:,:4]))==ref
counts=Counter(map(tuple,np.column_stack([g,hit])))
with (tmp/'acid_cap.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n'); w.writerow(['label',*names,'n'])
    for k,n in sorted(counts.items()):w.writerow([*k,n])
print('Verified supports and archived NT RT RE FT, joint NE NT RE RT. Queries/intent visits',len(Q),len(Q)*175)
print(names,hit.sum(0), 'FE/FT differences',(out[:,4]!=out[:,5]).sum(),'correctness switches',
      int(((hit[:,4]==0)&(hit[:,5]==1)).sum()),int(((hit[:,4]==1)&(hit[:,5]==0)).sum()))

