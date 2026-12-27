"""Optional geometric replay with authorized local cached inputs. No text or vector export.
Run from an unpacked evidence tree. Usage: reconstruct.py WORKSPACE NEW_PRIVATE_CACHE
Requires NumPy, pandas and Numba, single-threaded BLAS. See README.md for panel names.
"""
from pathlib import Path
import csv,gzip,sys
import numpy as np
from numba import njit
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'efficiency'))
from readouts import choose, segment, face

@njit
def costs(D,L,X,Q,redo_anchor):
    Z=np.empty((len(D),6))
    for j,d in enumerate(D):
        a=d.argmin()
        for u in range(2):
            T,aa,b,c=choose(d,L,3+u,6,X,Q[j])
            assert aa==a and a!=b and a!=c and b!=c
            Z[j,2*u]=min(segment(d[a],d[b],L[a,b])[0],segment(d[a],d[c],L[a,c])[0],segment(d[b],d[c],L[b,c])[0])
            Z[j,2*u+1]=T
        # Two FW linear minimizations and the same final closed-triangle projection.
        b=-1;h=np.inf
        for i in range(len(d)):
            v=-.5*(d[a]+L[a,i]-d[i])
            if v<h:h=v;b=i
        edge,t=segment(d[a],d[b],L[a,b])
        c=a;h=np.inf
        if t>0.:
            for i in range(len(d)):
                l=(1-t)*L[a,i]+t*L[b,i]-t*(1-t)*L[a,b]
                v=-.5*(edge+l-d[i])
                if v<h:h=v;c=i
        Z[j,4]=edge if c==a or c==b or b==a else face(d,L,a,b,c,X,Q[j])
        best=np.inf
        if redo_anchor:
            for i in range(len(d)-1):
                if i==a: continue
                for k in range(i+1,len(d)):
                    if k!=a:best=min(best,face(d,L,a,i,k,X,Q[j]))
        Z[j,5]=best
    return Z

def panel(w,t,task,setting,enc,gold):
    name=task+'-'+setting+'.npz'
    private=w/'RTIC-R1-Neurocomputing-20261217-revision/revision/private'
    file=name if enc=='BGE' else 'mpnet_'+name.replace('-','_')
    with np.load(private/file) as z:
        X,Q,C,Y=[np.ascontiguousarray(z[k]) for k in ('x','q','cuts','gold')]
    assert np.diff(C).min()>=3 and np.array_equal(Y,gold)
    assert max(abs(np.sum(Q**2,axis=1)-1))<1.e-10
    assert max(abs(np.sum(X**2,axis=1)-1))<1.e-10
    with np.load(private/name) as z:
        assert np.array_equal(z['cuts'],C)
    Z=np.empty((len(Q),len(C)-1,6))
    for i,(l,r) in enumerate(zip(C,C[1:])):
        x=X[l:r]
        D=np.ascontiguousarray(2.-2.*(Q@x.T))
        L=np.maximum(2.-2.*(x@x.T),0.)
        np.fill_diagonal(L,0.)
        Z[:,i,:]=costs(D,L,x,Q,enc=='MPNet')
    if enc=='BGE':
        with np.load(w/'MTR-CES-Neurocomputing-r77/tmp/inputs'/name) as z:
            assert np.array_equal(z['x'],X) and np.array_equal(z['q'],Q)
        with np.load(w/'CES-r100-budget/tmp'/name) as z:
            # Exhaustive anchored costs for the original BGE panels.
            Z[:,:,5]=z['A']
            assert abs(z['out'][:,:,[2,0,3]]-Z[:,:,[1,3,4]]).max()<1.e-10
    assert np.isfinite(Z).all() and (Z[:,:,5,None]<=Z[:,:,:5]+1.e-10).all()
    pred=Z.argmin(1)
    hit=(pred==Y[:,None])
    own=Z[np.arange(len(Q)),Y].copy()
    Z[np.arange(len(Q)),Y]=np.inf
    wrong,rival=Z.min(1),Z.argmin(1)
    if enc=='BGE':
        with np.load(w/'CES-r102-margin/numeric'/name) as z:
            for k,U in [('own',own),('wrong',wrong),('pred',pred),('rival',rival)]:
                assert abs(z[k][:,[2,0,3,-1]]-U[:,[1,3,4,5]]).max()<1.e-10
    np.savez(t/(enc+'-'+name),pred=pred,hit=hit,own=own,wrong=wrong,rival=rival)
    print(enc,name,hit.sum(0),flush=True)

def paired_inputs(w):
    import hashlib,json
    
    sys.path.insert(0,str(w/'kais-representative-faces/accuracy'))
    from external_rosters import roster
    private=w/'RTIC-R1-Neurocomputing-20261217-revision/revision/private'
    for task in ('BANKING77','HWU64'):
        rows=sum([list(z) for b in [False,True] for z in roster(task,b)],[])
        texts=list(dict.fromkeys(r[1] for r in rows))
        sig=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()
        mm=w/'RTIC-clean1-revision/encoder/bank.npz' if task=='BANKING77' else private/'hwu_mpnet.npz'
        with np.load(mm) as z:
            assert sig==z['sha']
            Z=z['x']
        ix={v:i for i,v in enumerate(texts)}
        for setting in ('full','cap10'):
            name=task+'-'+setting+'.npz'
            tr,te=roster(task,setting=='cap10')
            tr=sorted(tr,key=lambda rec:rec[2])
            with np.load(w/'MTR-CES-Neurocomputing-r77/tmp/inputs'/name) as z: q=z['queries']
            with np.load(w/'CES-r102-margin/numeric'/name) as z: qid=z['qid']
            assert list(q)==[r[1] for r in te] and list(qid.astype(str))==[r[0] for r in te]
            with np.load(private/('mpnet_'+name.replace('-','_'))) as z:
                assert np.array_equal(z['q'],Z[[ix[s] for i,s,_ in te]])
                assert np.array_equal(z['x'],Z[[ix[s] for i,s,_ in tr]])
            print('PASS paired input mapping',task,setting,flush=True)

def reconstruct(w,t):
    paired_inputs(w)
    t.mkdir(parents=True,exist_ok=False)
    with gzip.open(w/'MTR-CES-Neurocomputing-r21/revision/public/encoder_hits.csv.gz','rt',encoding='utf-8-sig') as f:
        f0=list(csv.DictReader(f))
    entries={}
    for task in ('BANKING77','HWU64'):
        for setting in ('cap10','full'):
            key=task+'-'+setting+'.npz'
            with np.load(w/'CES-r102-margin/numeric'/key) as z:
                y=z['y']
            data=[]
            for enc in ('BGE','MPNet'):
                fn=t/(enc+'-'+key)
                panel(w,t,task,setting,enc,y)
                with np.load(fn) as z:
                    hit,pred,own,wrong,rival=[z[k] for k in ('hit','pred','own','wrong','rival')]
                check=[r for r in f0 if (r['task'],r['budget'],r['encoder'])==(task,setting,enc)]
                assert list(map(lambda r:int(r['row']),check))==list(range(len(y)))
                assert np.array_equal(hit[:,:4],np.array([[int(r[k]) for k in ('NE','NT','RE','RT')] for r in check]))
                assert np.all(hit==(own<wrong)) and np.min(abs(own-wrong))>1.e-10
                data.append(np.column_stack([hit,own[:,3:],wrong[:,3:],rival[:,3]==rival[:,4],pred[:,3]==pred[:,4]]))
            # Rows jointly ordered across encoders, no record, label or example identifiers.
            B=np.column_stack(data)
            entries[key[:-4]]=B[np.lexsort(B.T[::-1])]
    np.savez_compressed(t/'matches.npz',**entries)
if __name__=='__main__': reconstruct(*map(Path,sys.argv[1:]))
