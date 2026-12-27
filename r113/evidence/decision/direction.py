"""Reference implementation of the offline directional certificate with small synthetic tests."""
import numpy as np


def reductions(gap, displacement2, outside, all_lengths, tol=1e-10):
    """Return directional, all-direction and scalar lower bounds on the squared-distance gain.

    Inputs are broadcastable scalars or arrays. The first two results include a cap at
    the available geometric gain, used only for roundoff protection.
    """
    G = np.maximum(gap, 0.)
    def raw(w):
        G0,E0,w0 = np.broadcast_arrays(G,displacement2,w)
        return np.divide((G0+E0)**2,4*w0*w0,out=np.zeros_like(G0,dtype=float),
                         where=(G0>tol)&(w0>tol))
    return np.minimum(raw(outside),G),np.minimum(raw(all_lengths),G),G**2/16


def bounds_from_witness(q, X, i, j, support, alpha, rival_cost, tol=1e-10):
    """Evaluate one reference winner. X contains that class's examples as rows.

    i,j denote the nearest example and CES second choice. support and alpha give
    one optimal nearest-anchored triangle and its weights. Both the witness and
    rival_cost must come from a separate offline search. Input ties use the caller's
    fixed order. A lower-dimensional witness can retain indices with zero weights.
    """
    q, X, alpha = (np.asarray(z,dtype=float) for z in (q,X,alpha))
    support = np.asarray(support,dtype=int)
    assert X.ndim==2 and q.shape==(X.shape[1],)
    assert i!=j and 0<=i<len(X) and 0<=j<len(X)
    assert 1<=len(alpha)<=3 and alpha.shape==support.shape
    assert len(set(support))==len(alpha) and i in support and min(support)>=0 and max(support)<len(X)
    assert np.min(alpha)>=-tol and abs(alpha.sum()-1.)<=tol
    assert abs(q@q-1.)<=tol and np.max(abs((X*X).sum(axis=1)-1.))<=tol
    assert np.linalg.norm(q-X[i])<=np.linalg.norm(X-q,axis=1).min()+tol
    a=X[i]
    h=X[j]-a
    step=np.clip((q-a)@h/(h@h),0.,1.) if h@h else 0.
    p=a+step*h
    z=alpha@X[support]
    B=(q-p)@(q-p)
    A=(q-z)@(q-z)
    assert A<=B+tol and A<=rival_cost+tol
    E=(z-p)@(z-p)
    lengths=alpha*np.linalg.norm(X[support]-p,axis=1)
    W=lengths[(support!=i)&(support!=j)].sum()
    gain, untrimmed, coarse=reductions(B-A,E,W,lengths.sum(),tol)
    return dict(anchor_cost=A,edge_cost=B,upper=B-gain,all_upper=B-untrimmed,
                scalar_upper=B-coarse,certified=bool(B-gain<rival_cost-tol))


def test():
    t=1/32
    q=[.6,.8,0.,0.]
    a=[1.,0.,0.,0.]
    b=[-1.,0.,0.,0.]
    v=[1.-t,t/2,np.sqrt(2*t-5*t*t/4),0.]
    w=[.6,3*t/4,0.,np.sqrt(.64-9*t*t/16)]
    alpha=.4/(2-t)
    beta=(.4-alpha*t)/2
    inputs=q,[a,b,v,w],0,1,[0,1,2],[1-alpha-beta,beta,alpha]
    out=bounds_from_witness(*inputs,.6393)
    assert out["certified"] and not bounds_from_witness(*inputs,.638)["certified"]
    assert out["upper"]<out["all_upper"]<=out["scalar_upper"]
    return out["anchor_cost"],out["upper"]

