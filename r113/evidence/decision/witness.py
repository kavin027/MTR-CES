"""Check two examples with exact rational Gram matrices. No sample data."""
from fractions import Fraction as F


def project(G, h, i, j):
    """Project q onto conv(a,i,j), accounting for all boundaries.

    Matrix G contains inner products of offsets from a, and h gives the
    inner products of these offsets with q-a. Return the maximum decrease
    from the initial squared distance to a, then the weights on i and j.
    """
    u,v,c = G[i,i],G[j,j],G[i,j]
    s,t = h[i],h[j]
    det = u*v-c*c
    assert det > 0
    cand = [(F(0), F(0)), (F(1), F(0)), (F(0), F(1)),
            (s/u,F(0)), (F(0),t/v), ((s*v-t*c)/det,(t*u-s*c)/det)]
    step = (t-s+u-c)/(u+v-2*c)
    cand.append((1-step, step))
    return max((2*(s*x+t*y)-(u*x*x+v*y*y+2*c*x*y),x,y)
               for x,y in cand if min(x,y,1-x-y)>=0)


def exact_example():
    # q=(.6,.8,0,0), a=e1, b=-e1. For t=1/32 take unit vectors
    # v=(1-t,t/2,sqrt(2t-5t^2/4),0), w=(.6,3t/4,0,sqrt(.64-9t^2/16)).
    t = F(1,32)
    base = F(4,5)  # ||q-a||^2
    h = {"b":F(4,5), "v":F(4,5)*t,"w":F(4,25)+F(3,5)*t}
    G = {("b","b"):F(4), ("v","v"):2*t, ("w","w"):base,
         ("b","v"):2*t, ("b","w"):F(4,5), ("v","w"):F(2,5)*t+F(3,8)*t*t}
    assert F(3,5)>F(3,5)-t/5>F(9,25)+F(3,5)*t>-F(3,5)
    gain = {i:h[i]**2/G[i,i] for i in h}
    assert h["b"]>h["w"]>h["v"] and gain["b"]>gain["w"]>gain["v"]
    B = base-gain["b"]
    # At p=.6 e1 the order by initial descent reverses after step fitting.
    slope_v, slope_w = F(2,5)*t,F(3,5)*t
    length = F(4,25)+F(6,5)*t
    best_step = slope_v**2/length
    assert slope_w>slope_v>0 and best_step>slope_w**2/B
    g, beta, alpha = project(G,h,"b","v")
    A = base-g
    assert min(alpha,beta,1-beta-alpha)>0
    E = alpha**2*(2*t-t*t)
    W2 = alpha**2*length
    bound = (B-A+E)**2/(4*W2)
    assert bound == best_step
    other = base-project(G,h,"b","w")[0]
    nearest = base-project(G,h,"v","w")[0]
    # Three equidistant unit points centered at (1-sqrt(T))q in the other
    # class give distance T. Their transverse components sum to zero.
    T, T_alt = F(6393,10000),F(638,1000)
    assert A<T_alt<B-bound<T<other<nearest
    # An orthogonal improvement attains equality in the lower bound.
    u = F(1,8)
    G["v","v"] = G["b","v"] = F(4,5)
    h["v"] = F(4,25)+F(4,5)*u
    assert h["v"]**2/G["v","v"] < gain["b"]
    g2, _, z = project(G,h,"b","v")
    E2 = z*z*B
    assert B-(base-g2) == E2 == (B-base+g2+E2)**2/(4*E2) == u*u
    return A,B-bound,T,other,nearest

