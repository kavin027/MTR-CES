"""Optional recovery of label-free frequency tables from prior predictions. Pass the local root of authorized caches. No text is read."""
from pathlib import Path
from collections import Counter
import json,csv,sys,hashlib,numpy as np
if not __debug__:raise SystemExit("Enable assertions")
out=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,header,records):
    with (out/name).open('w',newline='',encoding='ascii') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        for key,n in sorted(records.items()):w.writerow([*key,n])
def verify(path,h):
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,path
def meta(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))['panels']
w=Path(sys.argv[1])
t=w/'CES-r102-margin'
b100=w/'CES-r100-budget'
a=meta(t/'lock/blind.json')
b=meta(t/'lock/outcomes.json')
h=meta(b100/'lock/verified.json')
s=meta(w/'CES-r96-conditional/lock/predictions.json')
legacy=read(w/'MTR-CES-four-vertex-check/line_rows.csv')
sep,quartet,labels,barrier=Counter(),Counter(),Counter(),Counter()
centroids=Counter()
for key in h:
    cat,setting=key.split('-')
    fn=key+'.npz'
    pa=t/'blind'/fn
    pb=t/'numeric'/fn
    pv=b100/'verified'/fn
    verify(pa,a[key]['hash']);verify(pb,b[key]['hash']);verify(pv,h[key])
    with np.load(pa) as z:
        o,B,T,ids,coef=[z[k] for k in ('o','B','goal','ids','coef')]
    with np.load(pb) as z:
        y,qid,p,zr,zi,D=[z[k] for k in ('y','qid','pred','seq','seqI','oracle_cost')]
    with np.load(pv) as z:
        assert np.array_equal(z['row'],qid) and np.array_equal(z['y'],y)
        assert np.array_equal(z['pred'][:,:5],p[:,:5])
        four=z['pred'][:,9]
    assert np.array_equal(p[:,5],o)
    assert len(np.unique(qid))==len(y)
    # Two recovered support vertices. Re-use the ordered gain test from the outside supports.
    pp=b100/'tmp'/fn
    verify(pp,a[key]['cache'])
    with np.load(pp) as z:
        assert np.array_equal(z['A'].argmin(1),o)
        i=np.arange(len(y))
        assert np.array_equal(z['ids'][i,o,0,:2],ids[:,:2])
        assert np.allclose(z['D'][i,o,1],B,atol=1e-10,rtol=0)
    px=w/('MTR-CES-Neurocomputing-r82/work/inputs' if cat=='ACID' else 'MTR-CES-Neurocomputing-r77/tmp/inputs')/fn
    with np.load(px) as z:
        x,q,cuts=[z[k] for k in ('x','q','cuts')]
    frozen=meta(b100/'lock/classify.json')[key]
    for arr,k in [(q,'q'),(x,'x')]:
        assert hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()==frozen[k]
    with np.load(pb) as z:own,wrong=z['own'],z['wrong']
    joint=np.max(own[:,[0,3]]-own[:,5:6],axis=1)<=1e-10
    assert (np.abs(B-T)>1e-10).all()
    psi_values=np.zeros_like(T)
    # Every registered example enters a single normalized mean per intent.
    m=np.add.reduceat(x,cuts[:-1],axis=0)
    assert np.linalg.norm(m,axis=1).min()>0
    m/=np.linalg.norm(m,axis=1,keepdims=True)
    pred=(q@m.T).argmax(axis=1)
    for j,u in enumerate(y):
        centroids[setting,cat,int(u),int(pred[j]==u),int(p[j,0]==u)]+=1
    for i in np.flatnonzero(B-T>1e-10):
        ia,ib,u,v=ids[i]+cuts[o[i]]
        wy=coef[i,0]
        Y=(1-wy)*x[ia]+wy*x[ib]
        assert min(coef[i,1:])>1e-10
        outside=[j for j in (u,v) if j!=ib]
        d=x[outside]-Y
        psi=max(np.maximum(d@(q[i]-Y),0)**2/np.sum(d*d,1))
        psi_values[i]=psi
        rho=B[i]-T[i]
        assert abs(psi-rho)>1e-10 and abs(zi[i]-T[i])>1e-10
        assert psi<=B[i]-zr[i]+1e-10 and zi[i]>=zr[i]-1e-10
        cond=psi>rho and zi[i]>T[i]
        if cond:assert p[i,0]==o[i] and D[i,0]<T[i]
        sep[(setting,cat,len(outside),int(psi>rho),int(zi[i]<T[i]),int(D[i,1]<T[i]-1e-10),int(p[i,0]==o[i]),int(p[i,1]==o[i]),int(o[i]==y[i]),int(p[i,1]==y[i]))]+=1
    for i in np.flatnonzero(joint & (o!=y)):
        edge=B[i]; seq=zr[i]; final=D[i,0]
        assert edge>=seq-1e-10 and seq>=final-1e-10
        limit=own[i,5]
        assert T[i]<=limit+1e-10
        def stage(thresh):
            return next((k for k,z in enumerate([edge,seq,final]) if z<thresh-1e-10),3)
        barrier[setting,cat,int(p[i,3]==y[i]),int(p[i,0]==y[i]),int(p[i,0]==o[i]),stage(limit),stage(T[i]),int(B[i]-psi_values[i]<T[i]-1e-10),int(wrong[i,0]<limit-1e-10)]+=1
    if cat=='ACID':
        with np.load(w/'MTR-CES-Neurocomputing-r91/tmp/fourth'/f'{setting}_fourth.npz') as z:old=z['pred']
    else:
        data=[r for r in legacy if r['task']==cat and r['budget']==setting]
        assert [int(r['row']) for r in data]==list(range(len(y)))
        assert np.array_equal(y,[int(r['G']) for r in data])
        old=np.array([[int(r[k]) for k in ('T3','B4','line','H4')] for r in data])
    assert np.array_equal(old[:,0],p[:,0])
    ok=old==y[:,None]
    for j,u in enumerate(y):
        quartet[(setting,cat,int(u),*map(int,ok[j]),int(four[j]==u))]+=1
    if cat=='MICCS' and setting=='cap10':
        path=w/'CES-r96-conditional/out'/fn
        check=next(v for v in s if v['dataset']==cat and v['setting']==setting)
        verify(path,check['sha256'])
        with np.load(path) as z:P=np.stack([z[k] for k in ('RT','RE','NT','NE')],axis=1)
        assert np.array_equal(p[:,0],P[:,0]) and np.array_equal(p[:,2],P[:,2])
        for j,u in enumerate(y):
            mapping={int(u):0}
            pat=''.join(str(mapping.setdefault(int(k),len(mapping))) for k in P[j])
            labels[pat,]+=1
write('witness.csv','setting catalog s psi independent independent_refit RT_is_A IT_is_A A_correct IT_correct n',sep)
write('four.csv','setting catalog stratum RT B4 Line4 H4 FW4 n',quartet)
write('labels.csv','pattern n',labels)
write('barrier.csv','setting catalog FT_ok RT_ok RT_is_A annotated_stage winner_stage certified no_repair n',barrier)
write('means.csv','setting catalog label mean RT n',centroids)
