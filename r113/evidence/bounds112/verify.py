"""First-edge and post-scan bounds for unit dictionaries. No inference."""
import argparse, csv, math
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
EPS=1e-10
STRICT=1e-12

def rows(p):
    with (HERE.parent/p).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def check(g,da,s,delta,gain,rem):
    # rem is the improvement over the first edge of a reference fit.
    sigma=1-da/2
    assert -EPS<=sigma+1<=2+EPS and 0<=g<=1+EPS and -EPS<=s<=1+EPS
    assert 0<=delta<=gain+EPS and 0<=gain<=rem+EPS
    power=3*(g/2)**(2/3)
    b=power if g<=.25 else 4*g*(1-g) if g<.5 else 1.
    cap=1-sigma**2
    eta=min(b,cap)-g
    pre=eta-eta**2/4*(1+s*(1-eta/2))
    post=min(eta,(2-s)*math.sqrt(delta)+s*delta)-gain
    assert rem<=eta+EPS and eta<=9/16+EPS
    assert delta+EPS>=rem**2/4*(1+s*(1-rem/2))
    err=rem-gain
    assert err<=pre+EPS and pre<=eta-eta**2/4+EPS
    assert err<=post+EPS and post<=eta-gain+EPS
    return g,b,power,cap,eta,pre,post,err,gain,rem

def hull_witnesses():
    # Three-vertex sharpness family of Lemma 1 with known full hull projection.
    cases=0
    for first,grid in [(True,np.arange(101)/200),(False,np.arange(51,201)/100)]:
        for h in grid:
            tau=2*h if first else 1.
            a=np.array([1.,0,0])
            b=np.array([1-h,math.sqrt(h*(2-h)),0])
            v=b*np.array([1.,-1.,1.])
            q=np.array([1-tau,0,math.sqrt(tau*(2-tau))])
            z=np.array([max(1-h,0.),0.,0.])
            d=np.array([a,b,v])
            assert np.max((d-z)@(q-z))<EPS and np.max((d-a)@q)<EPS
            def cost(x):return np.dot(q-x,q-x)
            def step(x,u):
                den=np.dot(u-x,u-x)
                return x if not den else x+np.clip(np.dot(q-x,u-x)/den,0,1)*(u-x)
            y=step(a,b)
            g=max(0.,cost(a)-cost(y))
            delta=max(0.,cost(y)-cost(step(y,v)))
            rem=max(0.,cost(y)-cost(z))
            data=check(g,cost(a),y@y,delta,rem,rem)
            assert abs(cost(a)-cost(z)-data[1])<EPS
            mass=1 if h<=1 else 1/h
            p=np.array([1-mass,mass/2,mass/2])
            assert np.max(np.abs(p@d-z))<EPS
            for t in [0.,.01,.5,1.,rem/2,math.sqrt(delta)]:
                avg=p@np.array([cost(y)-cost((1-t)*y+t*x) for x in d])
                rhs=t*rem-(1-y@y)*t*t-(y@y)*t**3+t*np.linalg.norm(z-(1-t)*y)**2
                assert abs(avg-rhs)<EPS and avg<=delta+EPS
            cases+=1
    assert cases==251

def summary(s,c,v):
    g,b,power,cap,eta,pre,post,err,gain,rem=np.array(v).T
    def count(x):return int(x.sum())
    def med(x):return float(np.median(x))
    extra=np.minimum(power,cap)-np.minimum(b,cap)
    return dict(setting=s,catalog=c,n=len(v),
        middle=count((g>.25)&(g<.5)),last=count(g>=.5),
        envelope_vs_power=count(power-b>STRICT),
        additional_with_cap=count(extra>STRICT),cap_improves_envelope=count(b-cap>STRICT),
        median_gain_over_envelope=med((g+rem)/b),median_cap=med(cap),
        median_B_minus_g=med(b-g),median_eta=med(eta),median_before=med(pre),
        median_after=med(post),median_min_bound=med(np.minimum(pre,post)),
        median_observed_error=med(err),
        median_abs_error_over_bound=med(err/np.minimum(pre,post)),
        max_abs_error_over_bound=float(max(err/np.minimum(pre,post))),
        improved_by_scan_over_cap_and_observed_gain=count(eta-gain-post>STRICT),
        min_slack_before=float(min(pre-err)),min_slack_after=float(min(post-err)))

def main(write):
    if not __debug__:raise RuntimeError("Leave assertions enabled.")
    hull_witnesses()
    groups=defaultdict(list)
    for d,w in zip(rows("support107/directions.csv"),rows("witness106/open.csv"),strict=True):
        assert all(d[k]==w[k] for k in ('setting','catalog','pattern','third_in_outside'))
        edge=float(d['D_edge'])
        t=float(d['t'])
        length=float(d['edge_sq'])
        assert abs(edge-float(d['D_rival'])-float(w['rho']))<EPS
        assert 0<=t<=.5+EPS and length>0 and float(w['rho'])>EPS
        g=t*t*length
        s=1-t*(1-t)*length
        delta,gain,rem=[float(w[k]) for k in ('delta_R','joint_gain','G')]
        assert abs(delta-float(d['hR'])**2/float(d['LR']))<EPS
        data=check(g,edge+g,s,delta,gain,rem)
        assert min(data[5:7])>0
        for cat in (d['catalog'],'POOL'):groups[d['setting'],cat].append(data)
    report=[summary(s,c,v) for (s,c),v in sorted(groups.items())]
    assert len(report)==18
    assert [len(groups[s,'POOL']) for s in ('full','cap10')]==[4253,5747]
    for r in report:
        if r['catalog']=='POOL':print(r)
    if write:
        with (HERE/"summary.csv").open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(report[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(report)
    for r,saved in zip(report,rows('bounds112/summary.csv'),strict=True):
        assert saved.keys()==r.keys()
        for k,v in r.items():
            if isinstance(v,float):assert math.isclose(v,float(saved[k]),abs_tol=1e-11,rel_tol=1e-10),k
            else:assert str(v)==saved[k],k
    print('PASS 251 hull examples, 10,000 anchored winner checks, 18 summaries.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    main(p.parse_args().write)
