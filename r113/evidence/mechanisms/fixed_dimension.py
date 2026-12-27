"""Appendix A. Rational reversal and high-precision checks in dimension four."""
from fractions import Fraction as F
from itertools import combinations
from decimal import Decimal as M,localcontext

def dot(x,y):return sum(a*b for a,b in zip(x,y))
def sub(x,y):return tuple(a-b for a,b in zip(x,y))
def advance(p,t,d):return tuple(a+t*b for a,b in zip(p,d))
def dist(x,y):return dot(sub(x,y),sub(x,y))
def segment(q,p,x):
    v=sub(x,p);h=dot(sub(q,p),v);l=dot(v,v)
    step=min(1,max(0,h/l)) if l else 0
    r=advance(p,step,v)
    return h,dist(q,p)-dist(q,r),r
def triangle(q,a,b,c):
    u,v,y=sub(b,a),sub(c,a),sub(q,a)
    x,z,w=dot(u,u),dot(v,v),dot(u,v)
    h,k=dot(y,u),dot(y,v)
    det=x*z-w*w
    costs=[dist(q,segment(q,p,t)[2]) for p,t in combinations([a,b,c],2)]
    if det>0:
        i=(z*h-k*w)/det;j=(x*k-h*w)/det
        if min(i,j,1-i-j)>=0:costs.append(dot(y,y)-i*h-j*k)
    return min(costs)
def reverse():
    q=(F(0),F(0),F(1))
    a,b,c,d=[tuple(F(t,9) for t in v) for v in [(4,1,8),(-3,-6,6),(0,9,0),(-8,-4,1)]]
    assert all(dot(x,x)==1 for x in [q,a,b,c,d])
    assert dist(q,a)<dist(q,b)<dist(q,d)<dist(q,c)
    X={'a':a,'b':b,'c':c,'d':d}
    def h(t,p=a):return segment(q,p,X[t])[0]
    def g(t,p=a):return segment(q,p,X[t])[1]
    p=segment(q,a,b)[2];t=segment(q,a,d)[2]
    assert g('b')>g('d')>g('c') and g('c',p)>g('d',p)>0
    assert h('d')>h('b')>h('c') and h('b',t)>max(h('c',t),h('a',t),h('d',t))
    D={i:triangle(q,a,X[i[0]],X[i[1]]) for i in ['bc','bd','cd']}
    assert D['bd']<min(D['bc'],D['cd'])
    return dict(initial_seg=list(map(str,[g(z) for z in 'bcd'])),initial_slope=list(map(str,[h(z) for z in 'bcd'])),
            after_ab_CES_cd=list(map(str,[g(z,p) for z in 'cd'])),after_ad_FW_abcd=list(map(str,[h(z,t) for z in 'abcd'])),
            mse={u:str(v) for u,v in D.items()},diff=str(D['bc']-D['bd']))
def fixed(m):
    e=M(1)/(10**6*m*m)
    q=(M('.6'),M('.8'),M(0),M(0));a=(M(1),0,0,0);b=(-M(1),0,0,0)
    v=(1-e,e/2,M.sqrt(2*e-5*e**2/4),0);p=(M('.6'),M(0),M(0),M(0))
    c=4*M.sqrt(e);D=M('.64');K=D-M('.07')*e
    W=[]
    for i in range(m):
        x=c*(1-M(75)/64*i*e);h=3*e/4-(x-c)**2
        phi=M.sqrt(D-x*x-h*h)
        W.append((M('.6'),h,x,(-1)**i*phi))
    X=[a,b,v]+W
    assert max(abs(dot(z,z)-1) for z in X)<M('1e-74')
    assert dist(q,a)<dist(q,v)<min(dist(q,w) for w in W) and max(dist(q,w) for w in W)<dist(q,b)
    assert min(w[2] for w in W)>3*M.sqrt(e)
    vals=[segment(q,a,x) for x in X]
    assert max(vals[k][0] for k in range(len(X)) if k!=1)<vals[1][0]
    assert vals[1][1]>max(u[1] for u in vals[3:]) and min(u[1] for u in vals[3:])>vals[2][1]
    assert segment(q,p,v)[1]>max(segment(q,p,w)[1] for w in W)
    t=2/(5*(2-e))
    z=(p[0],t*v[1],t*v[2],0)
    assert abs(dist(q,z)-triangle(q,a,b,v))<M('1e-74')
    assert dist(q,z)<K<D-M('.04')*e
    inner=[dot(sub(q,z),sub(xx,z)) for xx in X]
    assert max(abs(t0) for t0 in inner[:3])<M('1e-74') and max(inner[3:])<0
    margins=[]
    for i in range(m):
        r=sub(q,p);slopes=[dot(r,x) for x in X]
        assert max(range(len(slopes)),key=slopes.__getitem__)==i+3
        margins.append(slopes[i+3]-max(slopes[:i+3]+slopes[i+4:]))
        p=segment(q,p,W[i])[2]
    assert min(margins)>0
    return (m, e, K-dist(q,z), min(margins))

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions.')
    rev=reverse()
    assert rev['initial_seg']==['121/918','0','1058/8829']
    assert rev['after_ab_CES_cd']==['968/845019','10201/13354146']
    assert rev['mse']['bc']=='9/101' and rev['mse']['bd']=='400/4547'
    assert rev['diff']=='523/459247'
    with localcontext() as ctx:
        ctx.prec=85
        for m in (1,2,3,4,8,16,32,64,128):
            _,delta,gap,margin=fixed(m)
            print(f'm={m:3d}  eps={delta:.6e}  gap={gap:.6e}  min margin={margin:.6e}')
    print('PASS Appendix A, nine sizes and the reversed ranking.')
