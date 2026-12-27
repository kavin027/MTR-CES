"""Reassignment control for the archived joint-refit FW supports. Run per README.md."""
import os, sys, io, hashlib, csv, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
TMP = HERE / "tmp"
TMP.mkdir(exist_ok=True)
for k in ("TEMP","TMP","TMPDIR","NUMBA_CACHE_DIR"):
    os.environ[k] = str(TMP)
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from numba import njit
assert __debug__
archive, vectors, paths = map(Path,sys.argv[1:4])
Z=zipfile.ZipFile(archive)
for f in ('binding17/permutation.py','binding17/lock.sha256','binding17/design.md',
          'code/fw21/score.py','code/fw21/coordinate.py','code/cross/public/readouts.py'):
    Z.extract('base/'+f,TMP)
sys.path[:0]=[str(TMP/'base'/'binding17'),str(TMP/'base'/'code')]
from permutation import lock, generators, cycle, NREP
from fw21.score import rescore
lock()
assert NREP==100
def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
def file_rows(f): return list(csv.DictReader(io.StringIO(Z.read(f).decode('utf-8-sig'))))
@njit
def assign(Q,X,D,L,W,C,donors,cl,low,pred):
    maxdiff=0.
    for i in range(len(Q)):
        a,b,c=W[i]
        score=rescore(D[i],L,X,Q[i],a,b,c)[2]
        maxdiff=max(maxdiff,abs(score-C[i]))
    for m in range(len(donors)):
        for i in range(len(Q)):
            j=donors[m,i]
            a,b,c=W[j]
            score=rescore(D[i],L,X,Q[i],a,b,c)[2]
            if score<low[m,i]:
                low[m,i]=score
                pred[m,i]=cl
    return maxdiff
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
def compute(index,h):
    task,budget=h['task'],h['budget']
    stem=task+'-'+budget+'.npz'
    old=np.load(io.BytesIO(Z.read("base/binding17/rows/"+stem)),allow_pickle=False)
    data=np.load(vectors/stem,allow_pickle=False)
    trajectory=np.load(paths/stem,allow_pickle=False)
    x,q,cuts=[np.ascontiguousarray(data[t]) for t in ['x','q','cuts']]
    for a,t in zip([x,q,cuts],['x','q','cuts']): assert digest(a)==h[t]
    support=trajectory['vertices'][:,:,1,:]
    n,nc,dim=support.shape
    assert n==len(q) and nc==len(cuts)-1 and dim==3
    assert np.array_equal(cuts,trajectory['cuts'])
    assert np.array_equal(np.diff(cuts),old['sizes'])
    assert np.array_equal(support[:,:,0],old['support'][:,0,:,0].T)
    assert np.array_equal(support[:,:,0],old['support'][:,1,:,0].T)
    a,b,c=support.transpose(2,0,1)
    nv=1+((b>=0)&(b!=a)).astype(int)+((c>=0)&(c!=a)&(c!=b)).astype(int)
    assert (support.min()>=-1 and np.min(a)>=0 and np.max(support)<65535)
    ref=trajectory['scores'][:,:,5]
    own=ref.argmin(1)
    assert np.array_equal(own,trajectory['pred'][:,5])
    assert np.array_equal(trajectory['pred'][:,[2,8]].T,old['base'][[1,3]])
    low=np.full((2,NREP,n),np.inf)
    pred=np.full(low.shape,255,np.uint8)
    streams=[generators(index,k) for k in [0,1]]
    changed=np.zeros((2,NREP),'i8'); exposed=np.zeros_like(changed)
    eligible=np.zeros(2,'i8')
    sha=hashlib.sha256()
    mx=0.
    if task=='MICCS':FD=2.-2.*(q@x.T)
    for cl,(i,j) in enumerate(zip(cuts,cuts[1:])):
        X=x[i:j]; L=np.maximum(0.,2.-2.*(X@X.T));np.fill_diagonal(L,0.)
        D=np.ascontiguousarray(FD[:,i:j] if task=='MICCS' else 2.-2.*(q@X.T))
        W=np.ascontiguousarray(support[:,cl,:],dtype=np.int32)
        assert W.max()<len(X)
        assert np.array_equal(D.argmin(1),W[:,0])
        ik=support_key(W)
        for k in (0,1):
            group=W[:,0] if k==0 else W[:,0].astype('i8')*65536+W[:,1]
            donor,num=cycle(group,streams[k])
            if k==0:sha.update(donor.tobytes())
            eligible[k]+=num
            different=ik[donor]!=ik
            changed[k]+=different.sum(1)
            exposed[k]+=different[:,own==cl].sum(1)
            delta=assign(q,X,D,L,W,ref[:,cl],donor,cl,low[k],pred[k])
            mx=max(mx,delta)
    assert mx<1.e-10 and np.isfinite(low).all() and pred.max()<nc
    assert sha.hexdigest()==old['donor_sha'][0] and eligible[0]==old['eligible'][0]
    gold=data['gold']
    assert digest(gold)==h['gold']
    for g in [old['gold'],trajectory['gold']]:assert np.array_equal(g,gold)
    results=[]
    for k,method in enumerate(('FT','pair-FT')):
        results+=statistics(task,budget,method,own,pred[k],gold,n*nc,eligible[k],changed[k],exposed[k])
    for arm,ri,method in [(0,1,'NT'),(1,3,'RT'),(2,3,'pair-RT')]:
        results+=statistics(task,budget,method,old['base'][ri],old['pred'][arm*2+1],gold,n*nc,
                            old['eligible'][int(arm==2)],old['changed'][arm],old['exposed'][arm])
    checks=dict(task=task,budget=budget,n=n,cells=n*nc,one=int((nv==1).sum()),two=int((nv==2).sum()),
                incomplete=int((c<0).sum()),repeat=int(((c>=0)&(nv<3)).sum()),
                input_check='match',donor_check='match',prediction_check='match',max_replay_error=mx)
    # Private outputs can only be retained in the designated temporary folder.
    np.savez_compressed(TMP/stem,own=own,swaps=pred)
    return results,checks
def dump(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
if __name__=='__main__':
    data=[]; checks=[]
    for index,h in enumerate(file_rows('base/revision/public/inputs.csv')):
        key=h['task']+'-'+h['budget']
        checkpoint=TMP/(key+'.csv')
        meta=TMP/(key+'-check.csv')
        if checkpoint.exists() and meta.exists():
            rec=list(csv.DictReader(checkpoint.open()))
            audit=next(csv.DictReader(meta.open()))
            assert len(rec)==5*NREP
        else:
            rec,audit=compute(index,h)
            dump(checkpoint,rec);dump(meta,[audit])
        print(key,audit,flush=True)
        data+=rec; checks.append(audit)
    assert len(data)==7000 and len(checks)==14
    dump(HERE/'assignments.csv',data);dump(HERE/'checks.csv',checks)

