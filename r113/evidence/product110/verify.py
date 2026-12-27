"""Verify the product bound on archived geometry and exact equality examples."""
from pathlib import Path
import csv
import sys
from math import sqrt
from fractions import Fraction as F
from itertools import zip_longest
from collections import defaultdict, Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EPS=1e-10

def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def family(t, perturb):
    # Exact inner products in orthogonal axes of squared lengths 1, r^2, s^2, s^2.
    x=1-2*t*t
    k=t/(1+t)-perturb
    d2=1-x*x
    weights=(1,d2*k,d2*(1-k),d2*(1-k))
    def dot(u,v):
        return sum(a*b*c for a,b,c in zip(u,v,weights))
    def sub(u,v):
        return tuple(i-j for i,j in zip(u,v))
    def sq(u):
        return dot(u,u)
    def gain(q,p,u):
        d=sub(u,p)
        a=dot(sub(q,p),d)
        assert 0<a<sq(d)
        return a*a/sq(d)
    a,b,q,p,m,y,z=(1,0,0,0),(-1,0,0,0),(x,1,0,1),(x,1,1,0),(x,1,-1,0),(x,0,0,0),(x,1,0,0)
    assert all(sq(u)==1 for u in (a,b,p,m,q))
    assert all(dot(q,a)>dot(q,u) for u in (p,m,b))
    g2=gain(q,a,b)
    assert g2==4*t**4==sq(sub(q,a))-sq(sub(q,y))
    assert gain(q,a,p)==gain(q,a,m)
    assert (g2>gain(q,a,p) if perturb else g2==gain(q,a,p))
    assert all(dot(sub(q,z),u)==0 for u in (a,b,p,m))
    ga=sq(sub(q,a))-sq(sub(q,z))
    gc=sq(sub(q,y))-sq(sub(q,z))
    assert gc==d2*k
    assert all(dot(sub(u,y),sub(b,a))==0 for u in (p,m))
    assert all(gain(q,y,u)==gc*k for u in (p,m))
    beta=(1+dot(sub(p,a),sub(m,a))/sq(sub(p,a)))/2
    assert beta*ga<=g2
    if not perturb:
        assert beta==t and ga==4*t**3 and gc==(1-beta)*ga
        assert (gc-gc*k)/ga==(1-t)/(1+t)

def check(d,w):
    assert all(d[k]==w[k] for k in ('setting','catalog','pattern','third_in_outside'))
    t,U,A,C,L,h,c,l,h2,f,c12,LR,hR=map(float,(d[x] for x in
        't edge_sq alpha_1 alpha_2 L1 h1 c1 L2 h2 c2 cross12 LR hR'.split()))
    n=int(w['outside'])
    G,E,W,J,rho=(float(w[k]) for k in ['G','E','L_out','joint_gain','rho'])
    assert 0<t<=.5+EPS and 0<rho<G and U>0 and L>0 and W>0
    # c_i = <x_i-y,b-a>. Shift the origin to a to recover beta.
    D=L+2*t*c+t*t*U
    v=1-c*c/(L*U)
    if n==1:
        assert C==0 and l==0 and float(d['alpha_b'])>0
        cs=(c+t*U)/sqrt(U*D)
        kap=v
    else:
        assert n==2 and l>0 and float(d['alpha_b'])==0.
        D2=l+2*t*f+t*t*U
        cs=(c12+t*(c+f)+t*t*U)/sqrt(D*D2)
        v2=1-f*f/(l*U)
        z=(c12-c*f/U)/sqrt(L*l)
        den=v+v2-2*z
        assert den>=-EPS
        lam=min(1,max(0,(v2-z)/den)) if den>0 else 0.
        kap=lam*lam*v+2*lam*(1-lam)*z+(1-lam)**2*v2
    beta=(1+cs)/2
    G2=t*t*U
    GA=G+G2
    assert -EPS<=beta<=1+EPS and -EPS<=kap<=1+EPS
    assert abs(W-(A*sqrt(L)+C*sqrt(l)))<=EPS
    assert abs(G+E-2*(A*h+C*h2))<=EPS
    gamma=((G+E)/(2*W))**2
    delta=max(0,hR)**2/LR
    assert abs(delta-float(w['delta_R']))<EPS
    assert E+EPS>=kap*W*W and G2+EPS>=beta*GA
    assert gamma+EPS>=kap*G and gamma<=delta+EPS and delta<=J+EPS
    actual=G-J
    product=(1-kap)*(1-beta)*GA
    assert actual>=-EPS and actual<=(1-kap)*G+EPS and (1-kap)*G<=product+EPS
    return Counter(n=1,product_pass=int(G-rho>product+EPS),angle_pass=int(kap*G>rho+EPS),
                   gamma_pass=int(gamma>rho+EPS),joint_pass=int(J>rho+EPS))

def main():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    for i in range(1,51):
        t=F(i,102)
        for perturb in (F(0),t/F(10**4)):
            family(t,perturb)
    agg=defaultdict(Counter)
    for d,w in zip_longest(rows('support107/directions.csv'),rows('witness106/open.csv')):
        result=check(d,w)
        for name in ('POOL',d['catalog']):
            for n in ('all',w['outside']):
                agg[d['setting'],name,n].update(result)
    assert [agg[s,'POOL','all']['n'] for s in ('full','cap10')]==[4253,5747]
    cols='setting catalog outside n product_pass angle_pass gamma_pass joint_pass'.split()
    report=[]
    for keys in sorted(agg):
        a=agg[keys]
        v=[a[k] for k in cols[4:]]
        assert v==sorted(v)
        report.append([*keys,str(a['n']),*map(str,v)])
        if keys[1]=='POOL': print(*report[-1])
    f=HERE/'checks.csv'
    if '--write' in sys.argv:
        with f.open('w',encoding='utf8',newline='') as stream:
            csv.writer(stream,lineterminator='\n').writerows([cols]+report)
    with f.open(encoding='utf8',newline='') as stream:
        assert list(csv.reader(stream))==[cols]+report
    print('PASS 50 exact ties and 50 strict first choices, 10000 open decisions.')
if __name__=='__main__':
    main()
