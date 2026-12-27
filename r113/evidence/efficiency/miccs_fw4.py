"""Complete the missing MICCS Frank-Wolfe predictions using the same three updates as the other catalogs."""
from pathlib import Path
import numpy as np
from matched import segment,njit
@njit
def scores(D,L):
    out=np.empty((len(D),2))
    for r in range(len(D)):
        d=D[r]
        i=d.argmin()
        ell=L[i].copy()
        z=d[i]
        for step in range(3):
            k=(d-ell).argmin()
            z,t=segment(z,d[k],ell[k])
            if step==1:out[r,0]=z
            if t<=0.:
                if step==0:out[r,0]=z
                break
            if step<2:ell=(1-t)*ell+t*L[k]-t*(1-t)*ell[k]
        out[r,1]=z
    return out

def getpred(base):
    for b in ['full','cap10']:
        tag='MICCS-'+b
        z=np.load(base/(tag+'.npz'))
        x,q,cuts,pred,y=[z[k] for k in ('x','q','cuts','pred','gold')]
        D=2.-2.*(q@x.T)
        vals=[]
        for a,h in zip(cuts,cuts[1:]):
            v=x[a:h]
            L=np.maximum(0.,2.-2.*(v@v.T))
            np.fill_diagonal(L,0)
            vals.append(scores(np.ascontiguousarray(D[:,a:h]),L))
        r=np.stack(vals,axis=1).argmin(axis=1)
        assert np.array_equal(pred[:,1],r[:,0])
        print(tag,'FW3 and FW4 hits',(r==y[:,None]).sum(axis=0))
        np.save(base/(tag+'-fw4.npy'),r[:,1])
if __name__=='__main__':
    import sys
    getpred(Path(sys.argv[1]))
