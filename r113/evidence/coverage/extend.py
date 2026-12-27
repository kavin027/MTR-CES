"""Optional offline reconstruction of ACID cell and certificate counters and FW4.
python -B extend.py ACID_DIRECTORY SUPPORT_DIRECTORY EMPTY_WORK_DIRECTORY
Use the cached binary64 vectors, squared distances and original ordered supports.
No model calls. Write all private intermediates to the supplied work folder only.
"""
from pathlib import Path
from collections import Counter
import csv,sys,hashlib,json
import numpy as np
from numba import njit
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'selection/acid_pools'))
from readouts import segment,face,guarded
@njit
def lengths(x):
    n=len(x); L=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            v=np.zeros(8)
            for p in range(0,x.shape[1],8):
                for k in range(8):v[k]+=x[i,p+k]*x[j,p+k]
            a=0.
            for k in range(8):a+=v[k]
            L[i,j]=L[j,i]=max(0.,2.-2.*a)
    return L
@njit
def fw(d,L):
    i=d.argmin(); ell=L[i].copy(); z=d[i]; z3=z
    for step in range(3):
        k=(d-ell).argmin()
        z,t=segment(z,d[k],ell[k])
        if step<2:z3=z
        if t<=0.:break
        if step<2:ell=(1-t)*ell+t*L[k]-t*(1-t)*ell[k]
    return z3,z
@njit
def panel(x,q,D,ix):
    tol=1.e-10; L=lengths(x)
    z=np.empty((len(D),8)); mask=np.zeros((len(D),6),np.int32)
    sums=np.zeros(9)
    for r,d in enumerate(D):
        a,b,j=int(ix[r,0]),int(ix[r,1]),int(ix[r,2])
        assert a>=0 and b>=0 and j>=0 and d[a]==d.min() and a!=b and a!=j and b!=j
        ab=L[a,b]
        E,t=segment(d[a],d[b],ab)
        A=t*np.sqrt(ab);C=(1-t)*np.sqrt(ab)
        fresh=min(A,C,d[a]-E)>tol
        bestS=bestF=np.inf
        S=F=angle=opta=0.
        bounds=np.zeros(4); upper=np.full((len(d),3),-np.inf)
        low=0.;num=0;opt=sel=-1
        for v in range(len(d)):
            if v==a or v==b:continue
            m,w=L[a,v],L[b,v]
            e=min(E,segment(d[a],d[v],m)[0],segment(d[b],d[v],w)[0])
            ell=(1-t)*m+t*w-t*(1-t)*ab
            h=(E+ell-d[v])/2
            if h>tol:num+=1
            s=segment(E,d[v],ell)[0]
            f=min(e,face(d,L,a,b,v,x,q[r]))
            assert f<=s+tol and s<=E+tol
            det=ab*m-0.25*(ab+m-w)**2
            k=max(0.,min(1.,det/(ab*ell))) if ab*ell>0. else 0.
            if s<bestS:bestS=s;sel=v
            if f<bestF:bestF=f;opt=v;opta=k
            if v==j:S=s;F=f;angle=k
            lo=hi=0.
            if e<E:
                if h<=0.:
                    assert E-e<=tol and E-f<=tol
                    sums[6]+=1
                bv=(np.sqrt(max(0.,d[b]-e))+np.sqrt(max(0.,d[v]-e)))**2
                alpha=(ell+(1-t)**2*ab-bv)/(2*(1-t)*ab)
                mid=ell-alpha**2*ab
                if mid<=tol or E-e<=tol:
                    lo=E-e;hi=E
                else:
                    K=(1-t)*mid-h*(1-t-alpha)
                    lo=hi=h*h/mid if K>=0 else E-e
            elif h>0.:
                lo=E-s;hi=min(h,E-.25*d[a]*d[a])
            low=max(low,lo)
            half=side=hi
            if e==E and h>tol and fresh and ell-2*h>tol:
                rho=np.sqrt(ell-2*h)
                if rho-h/C>tol:
                    half=min(hi,.5*h);side=min(hi,h/(2+(2*rho-h/C)/C))
            assert lo<=E-f+tol and E-f<=min(hi,half,side)+tol
            upper[v,0]=hi;upper[v,1]=half;upper[v,2]=side
            if v!=j:
                U=max(0.,E)
                if ell>1e-12 and not guarded(ab,m,w):
                    mid=det/ab
                    value=0. if h<=0. else h*h/mid if h<mid else 2*h-mid
                    U=min(U,max(0.,value)+tol)
                else:mask[r,5]=1
                for h1 in range(3):bounds[h1]=max(bounds[h1],upper[v,h1])
                bounds[3]=max(bounds[3],U)
        assert sel==j
        gain=E-bestF
        assert E-F+tol>=opta*gain
        sums[0]+=gain>1e-12
        if j!=opt:
            mask[r,0]=1
            if gain>1e-12:
                sums[1]+=1;sums[2]+=opta;sums[3]+=(E-S)/gain;sums[4]+=(E-F)/gain
                sums[5]+=angle*gain-(E-F)>tol
        if num>=2:
            mask[r,1]=1
            for g in range(3):
                mask[r,2+g]=int(np.sum(upper[:,g]>=low-tol)==1)
                assert upper[opt,g]>=low-tol
        z[r,0]=F;z[r,1]=bestF
        for g in range(4):
            z[r,2+g]=min(F,E-bounds[g])
            assert z[r,2+g]<=bestF+tol
        z[r,6],z[r,7]=fw(d,L)
    return z,mask,sums
def main(A,O,tmp):
    tmp.mkdir(exist_ok=True,parents=True)
    cut=np.load(A/'lock/split.npz')
    cuts=cut['cuts']; v=np.load(A/'private/v.npy',mmap_mode='r')
    q=v[cuts[-1]:]; D=np.load(A/'private/inner.npy',mmap_mode='r')
    assert len(q)==11042 and D.shape==(len(q),11130)
    exp={d['setting']:d['support_sha256'] for d in json.loads((here.parent/'selection/acid_shuffle/acid_donors.json').read_text())}
    for setting,ns in [('full',np.diff(cuts)),('cap10',cut['start'])]:
        with np.load(O/(setting+'-own.npz')) as data:W=data['supports']; own=data['own']
        assert hashlib.sha256(W.tobytes()).hexdigest()==exp[setting]
        sums=np.zeros(9); masks=[]; scores=[]
        for i,(a,n) in enumerate(zip(cuts,ns)):
            Z,M,R=panel(v[a:a+n],q,np.ascontiguousarray(D[:,a:a+n]),W[i,1])
            sums+=R;masks.append(M);scores.append(Z)
        Z=np.stack(scores,axis=1); M=np.stack(masks,axis=1)
        assert np.isfinite(Z).all()
        r=Z[:,:,0].argmin(1);c=Z[:,:,1].argmin(1);fw3=Z[:,:,6].argmin(1);fw4=Z[:,:,7].argmin(1)
        b=np.load(A/'blind'/('full.npz' if setting=='full' else 'start.npz'))['sc']
        assert np.array_equal(own[1],r) and np.abs(b[:,:,1]-Z[:,:,0]).max()<1e-10
        assert np.array_equal(b[:,:,2].argmin(1),fw3)
        i=np.arange(len(q)); V=Z[:,:,1:6].copy(); V[i,r,:]=np.inf
        gap=V.min(1)-Z[i,r,0,None]; P=gap[:,1:]>1e-10
        assert not (P & (r!=c)[:,None]).any()
        assert np.all(np.diff(P[:,:3].astype(int),axis=1)>=0)
        out=dict(r=r,c=c,fw3=fw3,fw4=fw4,nt=own[0],ft=own[2],difference=M[:,:,0].sum(1),winner=M[i,r,0],reaches=gap[:,0]<=1e-10,passes=P,pools=M[:,:,1:5].sum((0,1)),guard=(M[:,:,5].sum(1)>M[i,r,5]),sums=sums)
        np.savez_compressed(tmp/(setting+'.npz'),**out)
        print('inconclusive scan w/guard',((~P[:,3])&out['guard']).sum(), 'others',((~P[:,3])&~out['guard']).sum())
        print(setting,len(r),sum(r!=c),sum(out['difference']>0),out['difference'].sum(),P.sum(0),out['pools'],sums,flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

