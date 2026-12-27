"""Optional recovery from authorized inputs. See README.md. Run on an empty work folder."""
from pathlib import Path
import csv,sys
import numpy as np
from numba import njit
E=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(E/'coverage'))
from extend import lengths
from readouts import face,segment
@njit
def panel(x,q,D,L,ix):
    # Original case order and strict updates. Find the completion, R sequential/joint and the
    # sequential score of that completion in one pass, with the same edge-fallback code.
    out=np.zeros((len(D),13))
    for r,d in enumerate(D):
        a,b,j=int(ix[r,0]),int(ix[r,1]),int(ix[r,2])
        assert a>=0 and b>=0 and j>=0 and d[a]==d.min() and a!=b and a!=j and b!=j
        ab=L[a,b]
        E,t=segment(d[a],d[b],ab)
        bestS=bestF=np.inf;opt=sel=-1
        for v in range(len(d)):
            if v==a or v==b:continue
            m,w=L[a,v],L[b,v]
            ell=(1-t)*m+t*w-t*(1-t)*ab
            s=segment(E,d[v],ell)[0]
            f=min(E,face(d,L,a,b,v,x,q[r]))
            assert f<=s+1e-10 and s<=E+1e-10
            det=ab*m-0.25*(ab+m-w)**2
            k=max(0.,min(1.,det/(ab*ell))) if ab*ell>0. else 0.
            if s<bestS:bestS=s;sel=v
            if f<bestF:
                bestF=f;opt=v
                out[r,4]=s
                out[r,5]=k
                out[r,6]=ell
                out[r,7]=0.5*(E+ell-d[v])
                out[r,8]=((m+ab-w)*0.5-t*ab)
            if v==j:
                out[r,1]=s;out[r,2]=f;out[r,9]=k
        assert bestS>=out[r,1]-1e-10
        out[r,0]=E;out[r,3]=bestF;out[r,10]=ab;out[r,11]=opt;out[r,12]=t
    return out


def data(name,source,tmp):
    with np.load(source/(name+'.npz'),allow_pickle=False) as z:
        x,q,c,ids,A,y=[np.ascontiguousarray(z[k]) for k in ('x','q','cuts','ids','winner_A','gold')]
    assert x.dtype==q.dtype==np.float64 and ids.shape==(len(q),len(c)-1,3)
    assert c[0]==0 and c[-1]==len(x)
    assert np.all(np.diff(c)>=3)
    acid=name.startswith('ACID-')
    if acid:
        D=np.load(source/(name+'-squared.npy'),mmap_mode='r')
        assert D.shape==(len(q),len(x)) and D.dtype==np.float64
    Z=np.empty((len(q),len(c)-1,13))
    for ci,(l,r) in enumerate(zip(c,c[1:])):
        xx=x[l:r]
        if acid:
            L=lengths(xx)
            d=np.ascontiguousarray(D[:,l:r])
        else:
            L=np.maximum(2.-2.*(xx@xx.T),0.);np.fill_diagonal(L,0.)
            d=np.ascontiguousarray(2.-2.*(q@xx.T))
        Z[:,ci]=panel(xx,q,d,L,ids[:,ci])
    rp=Z[:,:,2].argmin(1)
    cp=Z[:,:,3].argmin(1)
    different=Z[:,:,11]!=ids[:,:,2]
    np.savez(tmp/(name+'.npz'),Z=Z,y=y,A=A,different=different,rp=rp,cp=cp)

if __name__!='__main__':raise ImportError('Use as a script only')
if not __debug__:raise SystemExit('Enable assertions')
if len(sys.argv)!=3:raise SystemExit('Usage: reconstruct.py SOURCE NEW_WORK_DIR')
source,T=map(Path,sys.argv[1:])
T.mkdir(parents=True,exist_ok=False)
def read(p):
    with (E/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
panels={}
switch=[]
for ref in read('coverage/decisions.csv'):
    cat,s=ref['dataset'],ref['setting']
    name=cat+'-'+s
    data(name,source,T)
    with np.load(T/(name+'.npz')) as z:
        Z,Y,A,M,R,C=[z[i] for i in ('Z','y','A','different','rp','cp')]
    n,k=M.shape
    i=np.arange(n)
    D0,S,F,Co,So,K,L,h,c,Kr,ab,_,t=np.moveaxis(Z,-1,0)
    gain=D0-Co
    usable=M&(gain>1e-12)
    old=[x for x in read('geometry/miss-sums.csv')+read('coverage/ac_angle.csv') if x['setting']==s and x.get('catalog',x.get('dataset'))==cat][0]
    assert int(M.sum())==int(old['different']) and usable.sum()==int(old.get('usable',old['different']))
    for key,count in [('changed',M.any(1).sum()),('winner',M[i,R].sum()),('switch',sum(R!=C)),('fixes',sum((R!=Y)&(C==Y))),('losses',sum((R==Y)&(C!=Y)))]:
        if int(ref[key])!=count:print('ERROR',cat,s,key,int(ref[key]),count);raise ValueError
    # Best competitor excluding the annotated class, as evaluated by RT.
    temp=F.copy();temp[i,Y]=np.inf
    role=np.zeros(M.shape,np.uint8)
    for j,ix in enumerate([A,Y,temp.argmin(1),R,C]):role[i,ix]|=2**j
    # This compact release stores only scalar terms for RT-C index disagreements.
    # Records independently sorted, cross-request links removed. Roles can overlap.
    raw=np.array([D0[usable],S[usable],F[usable],Co[usable],So[usable],K[usable],Kr[usable],
                  L[usable],h[usable],c[usable],ab[usable],t[usable],role[usable]]).T
    panels[name]=raw[np.lexsort(raw.T[::-1])]
    # On all classes including equal indices, reconstruct three gains from archived distances.
    refit=S-F; sel=So-S; plane=D0-So-K*gain
    eps=F-Co; room=(1-K)*gain
    assert np.min(np.array([refit.min(),sel.min(),plane.min(),eps.min()]))>-1e-10
    assert np.max(abs(room-refit-sel-plane-eps))<1e-10
    B0=room; B1=B0-refit; B2=B1-sel
    adv=F-F[i,R,None]+eps[i,R,None]
    edge=[]
    for B in (B0,B1,B2,eps):
        z=adv-B
        z[i,R]=np.inf
        edge.append(z.min(1))
    margins=np.array(edge).T
    assert np.array_equal(margins[:,3]>1e-10,R==C)
    assert np.min(np.diff(margins,axis=1))>-1e-10
    panels['margins_'+name]=margins[np.lexsort(margins.T[::-1])]
    print(name,n,k,usable.sum(),'status',np.sum(margins>1e-10,axis=0),'missing',np.sum(margins<=1e-10,axis=0),'min k',K[usable].min(),'min h',h[usable].min(),'reversal',np.sum(C!=R),flush=True)
    for ii in np.where(C!=R)[0]:
        r,w=R[ii],C[ii]
        switch.append(dict(catalog=cat,setting=s,RT_old=F[ii,r],RT_new=F[ii,w],C_old=Co[ii,r],C_new=Co[ii,w],
           gap_RT=F[ii,w]-F[ii,r],rival_gain=eps[ii,w],winner_gain=eps[ii,r],gap_C=Co[ii,r]-Co[ii,w],correct_RT=int(r==Y[ii]),correct_C=int(w==Y[ii])))
if len(panels)==32:
    target=T
    np.savez_compressed(target/'visits.npz',**panels)
    with (target/'changes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(switch[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(switch,key=lambda x:(x['setting'],x['catalog'],x['RT_old'])))

    with np.load(E/'angle108/visits.npz',allow_pickle=False) as ref:
        for key,x in panels.items():
            np.testing.assert_allclose(x,ref[key],rtol=0.,atol=1e-10)
    print('Reconstructed scalar inputs match the archive.')
