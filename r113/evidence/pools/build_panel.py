"""Rebuild the FW controls on the fixed Full pools. See README.md for prerequisites."""
from pathlib import Path
import sys, os, csv, io, hashlib, gzip, zipfile
P=Path(__file__).resolve().parent
tmp=P/'tmp';tmp.mkdir(exist_ok=True)
for var in ('TMPDIR','TEMP','TMP','NUMBA_CACHE_DIR'): os.environ[var]=str(tmp)
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[var]='1'
import numpy as np
from numba import njit

assert __debug__
if len(sys.argv)!=4:raise SystemExit("Usage: python -B build_panel.py R55_EVIDENCE_ZIP ORDERED_INPUT_DIRECTORY FW21_SCORE_DIRECTORY")
archive=zipfile.ZipFile(sys.argv[1])
vec,fw_root=map(Path,sys.argv[2:])
def records(f):
    data=archive.read(f)
    if f.endswith('.gz'):data=gzip.decompress(data)
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
for src in ['cross/__init__.py','cross/public/__init__.py','cross/public/readouts.py','fw21/coordinate.py','fw21/score.py']:
    p=tmp/'historical'/src
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes(archive.read('base/code/'+src))
(tmp/'historical/fw21/__init__.py').write_bytes(b'')
sys.path.insert(0,str(tmp/'historical'))
from fw21.score import rescore,segment
from cross.public.readouts import top
caps=(3,4,6,10)
@njit
def run(D,df,L,X,Q,mic,verts,orig_scores,orig_tr):
    # D uses historical nearest-pool distances, df the historical FW oracle.
    # Ties among nearest candidates and in the FW ranking use registration order.
    n,m=D.shape
    stats=np.zeros((5,8),np.int64)
    costs=np.empty((n,5,2))
    for r in range(n):
        d=D[r];f=df[r]
        a=d.argmin()
        assert a==f.argmin()
        cap=min(m,10)
        idx=np.zeros(cap,np.int64)
        vals=np.full(cap,np.inf)
        for v in range(m):top(v,d[v],idx,vals)
        pos0=-1;pos1=-1
        for p in range(cap):
            if idx[p]==orig_tr[r,0]:pos0=p
            if idx[p]==orig_tr[r,1]:pos1=p
        for t in range(5):
            size=m if t==4 else min(m,caps[t])
            stats[t,0]+=1
            if size<m and 0<=pos0<size and (0<=pos1<size or orig_tr[r,1]<0):
                # If both historical oracle winners are present, the steps and joint projection are unchanged.
                stats[t,1]+=1
                b=verts[r,1];c=verts[r,2]
                e=orig_scores[r,0];j=orig_scores[r,2]
            elif t<4 and size==m:
                stats[t,1]+=1
                b=verts[r,1];c=verts[r,2]
                e=orig_scores[r,0];j=orig_scores[r,2]
            else:
                # For K=All replay the original path and compare every intent, then reuse archived scores.
                b=-1;c=-1
                score=f[a];prev=0.;first=-1
                for st in range(2):
                    win=-1;key0=np.inf if mic else -np.inf
                    for p in range(size):
                        v=p if size==m else idx[p]
                        ell=L[a,v] if st==0 else (1.-prev)*L[a,v]+prev*L[first,v]-prev*(1.-prev)*L[a,first]
                        key=f[v]-ell if mic else .5*(score+ell-f[v])
                        if (key<key0 if mic else key>key0) or (key==key0 and v<win):
                            key0=key;win=v
                    if t==4:
                        assert win==orig_tr[r,st]
                    dist=L[a,win] if st==0 else (1.-prev)*L[a,win]+prev*L[first,win]-prev*(1.-prev)*L[a,first]
                    score,step=segment(score,f[win],dist)
                    if st==0:first=win;prev=step
                    if step<=0:
                        if mic:break
                    elif st==0:b=win
                    else:c=win
                e,_,j=rescore(f,L,X,Q[r],a,b,c)
                if t==4:
                    assert a==verts[r,0] and b==verts[r,1] and c==verts[r,2]
                    assert abs(e-orig_scores[r,0])<=1.e-10 and abs(j-orig_scores[r,2])<=1.e-10
                    assert e==orig_scores[r,0] and j==orig_scores[r,2]
                    e=orig_scores[r,0];j=orig_scores[r,2]
            count=1+int(b>=0 and b!=a)+int(c>=0 and c!=a and c!=b)
            stats[t,1+count]+=1
            stats[t,5]+=int(b<0 or c<0)
            stats[t,6]+=int((b>=0 and b==a) or (c>=0 and (c==a or c==b)))
            if count<3 and size>=3:stats[t,7]+=1
            costs[r,t,0]=e;costs[r,t,1]=j
    return costs,stats

def write(file,rows):
    with (P/file).open('w',encoding='utf-8',newline='') as g:
        wr=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)

from collections import Counter
checks=[];patterns=[];changes=[];width=[]
cases=records('base/revision/public/cases.csv.gz')
for row in records('base/revision/public/inputs.csv'):
    if row['budget']!='full': continue
    task=row['task'];name=task+'-full.npz'
    print('verifying',task,flush=True)
    with np.load(vec/name) as f:
        x,q,cuts,gold=[np.ascontiguousarray(f[k]) for k in ('x','q','cuts','gold')]
    for k,a in zip(('x','q','cuts','gold'),(x,q,cuts,gold)):
        assert hashlib.sha256(a.tobytes()).hexdigest()==row[k]
    for K in caps:
        width.append(dict(task=task,K=K,class_count=len(cuts)-1,already_full=int((np.diff(cuts)<=K).sum()),queries=len(gold)))
    cached=[c for c in cases if c['task']==task and c['budget']=='full']
    cached.sort(key=lambda r:int(r['row']))
    assert len(cached)==len(q) and all(int(r['row'])==j for j,r in enumerate(cached))
    with np.load(fw_root/name) as f:
        assert len(f['row'])==len(q) and np.all(np.diff(f['row'])>0) # MICCS uses original source row IDs.
        for key,a in [('gold',gold),('cuts',cuts)]:
            assert np.array_equal(f[key],a)
        scores=f['scores'];oldpred=f['pred'];verts=f['vertices'];trials=f['trials']
        assert np.array_equal(oldpred,scores.argmin(1))
    with np.load((vec/name).with_suffix('.out')) as g:
        pool=g['pool'];pr=g['pr']
    assert np.array_equal(oldpred[:,(7,8)],pr[:,(1,2)])
    assert np.array_equal(oldpred[:,(0,2)],pool[:,0,2:4])
    big=2.-2.*(q@x.T)
    stats=np.zeros((5,8),np.int64)
    scores_fw=np.empty((len(q),len(cuts)-1,5,2))
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        X=x[a:b]
        L=np.maximum(0.,2.-2.*(X@X.T));np.fill_diagonal(L,0.)
        d=np.ascontiguousarray(big[:,a:b])
        df=d if task=='MICCS' else np.ascontiguousarray(2.-2.*(q@X.T))
        v,checks_i=run(d,df,L,X,q,task=='MICCS',verts[:,i,1],scores[:,i,3:6],trials[:,i])
        stats+=checks_i
        scores_fw[:,i]=v
    assert np.isfinite(scores_fw).all()
    preds=scores_fw.argmin(1)
    assert np.array_equal(oldpred[:,(3,5)],preds[:,-1])
    assert (stats[:,2:5].sum(1)==stats[:,0]).all()
    for j,K in enumerate((*caps,'all')):
        re,rt=(pool[:,j,2],pool[:,j,3]) if j<4 else (oldpred[:,6],oldpred[:,8])
        spread=(pool[:,j,1]==gold) if j<4 else np.array([int(r['SpreadAll'])==0 for r in cached])
        fe,ft=preds[:,j].T
        keys=['NE','NT','RE','RT','ST','FE','FT']
        corr=np.column_stack((oldpred[:,0]==gold,oldpred[:,2]==gold,re==gold,rt==gold,spread,fe==gold,ft==gold)).astype('int8')
        if j==4:assert np.array_equal(corr[:,[5,6]],(oldpred[:,(3,5)]==gold[:,None]))
        for pos,code in enumerate(keys[:5]):
            k=code if pos<2 else ((code+str(K)) if j<4 else ('SpreadAll' if pos==4 else code))
            assert np.array_equal([int(r[k])==0 for r in cached],corr[:,pos])
        fields=['stratum',*keys,'different']
        strata=np.array([int(r['stratum']) for r in cached])
        assert len(set(zip(strata,gold)))==len(set(strata))==len(set(gold))
        counts=Counter(map(tuple,np.column_stack((strata,corr,(rt!=ft).astype(int)))))
        for pat,nn in sorted(counts.items()):
            patterns.append(dict(task=task,K=K,**dict(zip(fields,pat)),n=nn))
        checks.append(dict(task=task,K=K,n=len(q),**dict(zip(['comparisons','reused','one','two','three','skipped','repeat','short_despite_pool'],stats[j]))))
        print(task,K,'FE FT RE RT',*[v.sum() for v in (fe==gold,ft==gold,re==gold,rt==gold)],stats[j],flush=True)
    # Pair K=10 and All on the very same requests before aggregating.
    fits=[pool[:,3,2],pool[:,3,3],preds[:,3,0],preds[:,3,1],
          oldpred[:,6],oldpred[:,8],oldpred[:,3],oldpred[:,5]]
    corr=(np.column_stack(fits)==gold[:,None]).astype(int)
    fields='stratum RE10 RT10 FE10 FT10 RE RT FE FT'.split()
    for pat,nn in sorted(Counter(map(tuple,np.column_stack((strata,corr)))).items()):
        changes.append(dict(task=task,**dict(zip(fields,pat)),n=nn))
    del big,scores_fw,scores,trials,verts
write('audit.csv',checks)
write('patterns.csv',patterns)
write('changes.csv',changes)
write('width.csv',width)

