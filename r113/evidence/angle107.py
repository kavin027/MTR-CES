"""Recompute Fig. 4 and account for slack in the sharp loss bound.
The archived sums identify selection plus plane slack together, not separately.
Run from any directory. No fitted data or random draws.
"""
import csv
from pathlib import Path
from statistics import mean
import numpy as np

root=Path(__file__).resolve().parent
def records(name):
    with (root/name).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check_inequality():
    # The construction in Theorem 1 for both tied and unique choices.
    for k in (.1,.25,.5,.75,.9):
        for rho in (k, k+(1-k)*.01):
            x=.5; d=np.sqrt(1-x*x); tau=1e-4
            V=(k+np.sqrt((1-k)*(4-k)))/2
            a=np.array([1.,0,0,0]); b=-a; y=x*a
            v=np.array([V,np.sqrt(1-V*V),0,0])
            w=np.array([x,d*np.sqrt(rho),d*np.sqrt(1-rho),0])
            q=np.array([x,tau,0,np.sqrt(d*d-tau*tau)])
            def seg(o,p):
                h=(q-o)@(p-o); L=(p-o)@(p-o)
                return max(h,0)**2/L
            assert all(np.isclose(z@z,1,rtol=0,atol=1e-14) for z in (a,b,v,w,q))
            assert all(q@a>q@z for z in (b,v,w))
            assert seg(a,b)>max(seg(a,v),seg(a,w))
            joint=[]; gains=[]; kappas=[]
            for z in (v,w):
                K=np.column_stack((b-a,z-a))
                c=np.linalg.solve(K.T@K,K.T@(q-a))
                assert min(c)>0 and sum(c)<1
                p=a+K@c
                joint.append((p-y)@(p-y))
                gains.append(seg(y,z))
                kappas.append(1-((z-y)@a)**2/((z-y)@(z-y)))
            np.testing.assert_allclose(np.array(joint)/tau**2,[1,rho],atol=1e-9,rtol=0)
            np.testing.assert_allclose(np.array(gains)/tau**2,[k,rho],atol=1e-9,rtol=0)
            np.testing.assert_allclose(kappas,[k,1],atol=1e-12,rtol=0)
            assert joint[0]>joint[1]
            if rho>k: assert gains[1]>gains[0]
            # w wins the segment comparison (tie resolved in its favor).
            lhs=(1-k)*joint[0]-(joint[0]-joint[1])
            rhs=(joint[1]-gains[1])+(gains[1]-gains[0])
            assert np.isclose(lhs,rhs,atol=1e-9*tau**2,rtol=0)
    print('PASS Theorem 1 unit-vector construction, equality and strict cases.')

def check_fig4():
    data=records('geometry/miss-sums.csv')+records('coverage/ac_angle.csv')
    assert len(data)==16
    assert sum(int(r['different']) for r in data)==210947
    assert sum(int(r.get('usable',r['different'])) for r in data)==210935
    assert sum(int(r['false_bound']) for r in data)==150991
    for s in ('full','cap10'):
        part=[r for r in data if r['setting']==s]
        assert len(part)==8
        assert len({r.get('catalog',r.get('dataset')) for r in part})==8
        av=[]
        for r in part:
            n=int(r.get('usable',r['different']))
            a,q,t=(100*float(r[key+'_sum'])/n for key in ('angle','sequential','joint'))
            assert 0<=a<=q+1e-9 and q<=t+1e-9 and t<=100+1e-9
            av.append((a,q,t))
        a,q,t=map(mean,zip(*av))
        assert round(t,2)=={'full':96.06,'cap10':95.07}[s]
        print(f'{s}: bound {a:.6f}, sequential {q:.6f}, joint {t:.6f}, refit {t-q:.6f}, selection + feasibility {q-a:.6f}, total slack {t-a:.6f} pp')
if __name__=='__main__':
    if not __debug__: raise SystemExit('Enable Python assertions')
    check_inequality()
    check_fig4()
