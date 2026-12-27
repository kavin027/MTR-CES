"""Check the sharp unit-sphere envelope and the scale of the residuals. No inference."""
from pathlib import Path
import sys, csv, math
from fractions import Fraction as Q
from collections import defaultdict
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
TOL=1e-10

def read(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def table(name,data):
    p=OUT/name
    if '--write' in sys.argv:
        with p.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    rows=list(read('scale111/'+name))
    for row,ref in zip(rows,data,strict=True):
        assert row.keys()==ref.keys()
        for k,v in ref.items():
            if type(v) is float:
                assert math.isclose(float(row[k]),v,abs_tol=2e-12,rel_tol=2e-12),(k,row[k],v)
            else:
                assert row[k]==str(v),(name,k,row[k],v)

def envelope(g):
    assert -TOL<=g<=1+TOL
    if g<=.25:return 3*(max(0.,g)/2)**(2/3)
    if g<.5:return 4*g*(1-g)
    return 1.

def witness(h,low):
    # Orthogonal basis a,e,f. Scale e,f so all dot products are rational.
    # A zero scale at an endpoint represents a collapsed coordinate.
    l=2*h if low else Q(1)
    weights=(Q(1),2*h-h*h,2*l-l*l)
    dot=lambda x,y:sum(s*u*v for s,u,v in zip(weights,x,y))
    sub=lambda x,y:tuple(u-v for u,v in zip(x,y))
    a=(1,0,0); p=(1-h,1,0); m=(1-h,-1,0); q=(1-l,0,1)
    assert all(dot(v,v)==1 for v in (a,p,m,q))
    assert dot(q,a)>=max(dot(q,p),dot(q,m))
    def gain(x):
        w=sub(x,a); u=dot(sub(q,a),w); d=dot(w,w)
        assert 0<=2*u<=d
        return u*u/d if d else Q(0)
    g=gain(p)
    assert gain(m)==g==(2*h**3 if low else h/2)
    # A feasible convex combination with the projection variational inequality.
    b=Q(1) if h<=1 else 1/h
    z=tuple((1-b)*i+b*(j+k)/2 for i,j,k in zip(a,p,m))
    assert 0<=b<=1 and z[0]==max(0,1-h)
    assert all(dot(sub(q,z),sub(v,z))<=0 for v in (a,p,m))
    G=dot(sub(q,a),sub(q,a))-dot(sub(q,z),sub(q,z))
    assert G==(3*h*h if low else 4*g*(1-g) if g<Q(1,2) else 1)
    assert abs(float(G)-envelope(float(g)))<1e-13
    return g

def check():
    gs=[witness(Q(i,200),True) for i in range(101)]
    gs.extend(witness(Q(i,100),False) for i in range(51,201))
    assert len(set(gs))==251 and {Q(0),Q(1,4),Q(1,2),Q(1)}<=set(gs)
    print('PASS 251 rational sphere witnesses including breakpoints and endpoints.')
    j=np.linspace(0,2,2001)
    for g in np.linspace(0,1,1001):
        assert (2*np.minimum(j,np.sqrt(2*g*j))-j**2).max()<=envelope(g)+1e-12

def product_fraction(d,w):
    # Compute the two angle factors from the archived edge Gram entries.
    # Indices 1 and 2 here run over the partners outside the greedy edge.
    t,U=map(float,(d['t'],d['edge_sq']))
    l,c=float(d['L1']),float(d['c1'])
    a=l+2*t*c+t*t*U
    v=1-c*c/(l*U)
    if int(w['outside'])==1:
        cos=(c+t*U)/math.sqrt(a*U)
        k=v
    else:
        m,b,x=map(float,(d['L2'],d['c2'],d['cross12']))
        cos=(x+t*(c+b)+t*t*U)/math.sqrt(a*(m+2*t*b+t*t*U))
        u=1-b*b/(m*U)
        p=(x-c*b/U)/math.sqrt(l*m)
        width=v+u-2*p
        step=min(1.,max(0.,(v-p)/width)) if width>0 else 0.
        k=v+2*step*(p-v)+step*step*width
    return (1-k)*(1-cos)/2

def main():
    if not __debug__:raise RuntimeError("Assertions required")
    check()
    groups=defaultdict(list)
    D=read('support107/directions.csv')
    W=read('witness106/open.csv')
    for d,w in zip(D,W,strict=True):
        assert all(d[k]==w[k] for k in ('catalog','setting','pattern','third_in_outside'))
        g=float(d['t'])**2*float(d['edge_sq'])
        G,J,rho=map(float,(w[x] for x in ('G','joint_gain','rho')))
        GA=g+G
        assert abs(float(d['D_edge'])-float(d['D_rival'])-rho)<=TOL
        assert 0<rho<G and -TOL<=J<=G+TOL and 0<g<=1+TOL
        assert GA<=envelope(g)+TOL
        prod=product_fraction(d,w)
        assert G-J<=prod*GA+TOL
        assert abs(float(d['hR'])**2/float(d['LR'])-float(w['delta_R']))<TOL
        for c in ['POOL',d['catalog']]:
            for outside in ['all',w['outside']]:
                groups[w['setting'],c,outside].append([g,GA,G-J,envelope(g),prod])
    product={(v['setting'],v['catalog'],v['outside']):v for v in read('product110/checks.csv')}
    result=[]
    for key,v in sorted(groups.items()):
        s,c,n=key
        g,GA,loss,F,U=np.asarray(v).T
        ref=product[key]
        assert len(v)==int(ref['n'])
        a=dict(setting=s,catalog=c,outside=n,n=len(v),small=int(sum(g<=.25)),
               middle=int(sum((g>.25)&(g<.5))),upper=int(sum(g>=.5)),
               min_g=float(g.min()),max_g=float(g.max()),median_gain_fraction=float(np.median(GA/F)),
               max_gain_fraction=float(np.max(GA/F)),median_product_fraction=float(np.median(U)),median_loss_fraction=float(np.median(loss/GA)),
               p95_loss_fraction=float(np.percentile(loss/GA,95)),max_loss_fraction=float(np.max(loss/GA)),
               product_pass=int(ref['product_pass']),gamma_pass=int(ref['gamma_pass']))
        result.append(a)
        if c=='POOL':print(s,n,len(v),a['small'],a['middle'],a['upper'],
             'median G_A/F, max G_A/F, p95 loss (%)',*[round(100*a[k],4) for k in ['median_gain_fraction','max_gain_fraction','p95_loss_fraction']])
    assert [len(groups[s,'POOL','all']) for s in ('full','cap10')]==[4253,5747]
    table('scale.csv',result)
    print('PASS 10,000 open decisions. No estimate of population coverage.')

if __name__=='__main__':main()
