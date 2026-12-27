"""Optional regeneration of scalar comparisons from locally held registered vectors and cached triples.
Arguments: input root W with CES-r100-budget/{tmp,lock}, CES-r102-margin/{numeric,lock},
MTR-CES-Neurocomputing-r77/tmp/inputs, MTR-CES-Neurocomputing-r82/work/inputs.
Not needed for replay. Input archives are NOT part of the numerical release.
"""
import csv,gzip,hashlib,io,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def dot(a,b):return np.einsum('ij,ij->i',a,b)
def norm2(x):return dot(x,x)
def proj(q,a,b,c):
    u,v,h=b-a,c-a,q-a
    uu,vv,uv=norm2(u),norm2(v),dot(u,v)
    f,g=dot(u,h),dot(v,h)
    den=uu*vv-uv**2
    aa,bb=(vv*f-uv*g)/np.where(den>1.e-14,den,1),(uu*g-uv*f)/np.where(den>1.e-14,den,1)
    z=a+u*aa[:,None]+v*bb[:,None]
    best=np.where((den>1.e-14)&(aa>=0)&(bb>=0)&(aa+bb<=1),norm2(q-z),np.inf)
    for x,y in ((a,b),(a,c),(b,c)):
        p=y-x
        t=norm2(p)
        step=np.clip(dot(q-x,p)/np.where(t>1.e-15,t,1),0,1)
        y0=x+p*step[:,None]
        d=norm2(q-y0)
        z=np.where((d<best)[:,None],y0,z)
        best=np.minimum(best,d)
    r=np.sqrt(norm2(z))
    assert np.all(r>1.e-10)
    return r,dot(q,z)/r,best
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main(w):
    folder=w/'CES-r100-budget'
    frozen=w/'CES-r102-margin'
    p=json.loads((folder/'lock/classify.json').read_text(encoding='utf-8-sig'))['panels']
    labels=json.loads((frozen/'lock/outcomes.json').read_text(encoding='utf-8-sig'))['panels']
    assert len(p)==16 and labels.keys()==p.keys()
    with gzip.GzipFile(str(ROOT/'geometry.csv.gz'),'wb',mtime=0) as b, io.TextIOWrapper(b,encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['catalog','setting','m_A','m_FT','m_R','u_FT','u_R','same_rival','cost_switch','r_yF','t_yF','r_yR','t_yR','r_jF','t_jF','r_jR','t_jR'])
        for name in sorted(p):
            task,s=name.split('-')
            FN=name+'.npz'
            pa=folder/'tmp'/FN
            py=frozen/'numeric'/FN
            px=w/('MTR-CES-Neurocomputing-r82/work/inputs' if task=='ACID' else 'MTR-CES-Neurocomputing-r77/tmp/inputs')/FN
            assert sha(pa)==p[name]['file'] and sha(py)==labels[name]['hash']
            with np.load(px) as d:X,Q,cuts=d['x'],d['q'],d['cuts']
            assert ah(X)==p[name]['x'] and ah(Q)==p[name]['q']
            assert np.max(abs(norm2(Q)-1))<1.e-10
            with np.load(pa) as d:
                ids,cost=d['ids'],d['out']
                assert np.array_equal(cuts,d['cuts'])
            with np.load(py) as d:
                y,jf,jr=d['y'],d['rival'][:,3],d['rival'][:,0]
                m=d['wrong']-d['own']
                u=d['own']-d['own'][:,[-1]]
            n=len(y)
            ii=np.arange(n)
            switch=cost[ii,jf,0]-cost[ii,jr,0]
            assert np.all(switch>=0)
            parts=[m[:,-1],m[:,3],m[:,0],u[:,3],u[:,0],(jf==jr).astype(int),switch]
            for j,k in ((y,3),(y,0),(jf,3),(jf,0)):
                v=ids[ii,j,k,:3].astype(int)
                v=np.where(v<0,v[:,[0]],v)
                assert np.all(v>=0) and np.all(v<np.diff(cuts)[j,None]),(name,k,v.min(),v.max())
                xyz=cuts[j,None]+v
                r,t,d=np.concatenate([np.column_stack(proj(Q[b:b+256],*(X[idx] for idx in xyz[b:b+256].T))) for b in range(0,n,256)]).T
                err=max(abs(d-cost[ii,j,k]))
                assert err<1.e-10,(name,k,err)
                parts.extend([r,t])
            writer.writerows((task,s,*row) for row in sorted(zip(*parts)))
            print(name,n,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
