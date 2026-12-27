"""Reconstruct the three terms of Theorem 1, and check C vs RT decisions.
Run with Python and NumPy. This script reads only the anonymous paper evidence.
"""
from pathlib import Path
import csv,sys
import numpy as np
from statistics import mean

HERE=Path(__file__).resolve().parent
def rows(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.)

def table(name,raw):
    if '--write' in sys.argv:
        with (HERE/name).open('w',encoding='ascii',newline='') as f:
            w=csv.DictWriter(f,list(raw[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(raw)
    past=rows(name)
    assert len(raw)==len(past)
    for r,s in zip(raw,past):
        assert r.keys()==s.keys()
        for key,v in r.items():
            if isinstance(v,str):assert s[key]==v
            elif isinstance(v,(int,np.integer)):assert int(s[key])==v
            else:close(float(s[key]),v,1e-9)

def main():
    costs=rows('../geometry/miss-sums.csv')+rows('../coverage/ac_angle.csv')
    check=rows('../coverage/decisions.csv')
    assert len(costs)==len(check)==16
    events=rows('changes.csv')
    assert len(events)==10
    for z in events:
        f=lambda k:float(z[k])
        close(f('RT_new')-f('RT_old'),f('gap_RT'))
        close(f('C_old')-f('C_new'),f('gap_C'))
        close(f('RT_new')-f('C_new'),f('rival_gain'))
        close(f('RT_old')-f('C_old'),f('winner_gain'))
        close(f('rival_gain')-f('winner_gain'),f('gap_RT')+f('gap_C'))
        assert min(f('gap_RT'),f('gap_C'))>1e-10 and abs(f('winner_gain'))<=1e-10
    summary=[]
    roles=[]
    stages=[]
    with np.load(HERE/'visits.npz',allow_pickle=False) as arr:
        assert len(arr.files)==32
        for rec in check:
            cat=rec['dataset'];s=rec['setting']
            name=cat+'-'+s
            old,=[r for r in costs if r.get('catalog',r.get('dataset'))==cat and r['setting']==s]
            n=int(rec['n'])
            raw=arr[name]
            assert raw.ndim==2 and raw.shape==(int(old.get('usable',old['different'])),13)
            assert np.isfinite(raw).all()
            D,S,F,C,Sstar,K,Kr,L,h,c,A,t,role=raw.T
            assert np.all((A>0)&(L>0)&(h>0)&(K>0)&(K<=1)&(t>0)&(t<=.5+1e-10))
            assert np.all((role>=0)&(role<=31)&(role%1==0))
            close(1-c*c/(A*L),K)
            close(h*h/L,D-Sstar)
            assert (h/L<=.5+1e-10).all()
            g=D-C
            assert np.all(g>1e-12)
            a=S-F
            b=Sstar-S
            p=D-Sstar-K*g
            # The affine plane has coordinates y + theta*(v-y) - theta*c/A*(b-a).
            # Its projection is feasible iff all three weights are nonnegative.
            theta=h/(K*L)
            wb=t*(1-theta)-theta*c/A
            wa=1-theta-wb
            inside=(np.minimum(np.minimum(wa,wb),theta)>=0.)
            close(p[inside],0.)
            close(p,K*((h*h/(K*L))-g))
            # Independent reconstruction in the plane of the optimal triangle:
            # y is the origin, a and b are on the horizontal axis. Only when the
            # projected query lies outside does it have positive distance to T.
            ex=np.sqrt(A)
            ay,by=-t*ex,(1-t)*ex
            vx,vy=c/ex,np.sqrt(K*L)
            py=h/vy
            def edge_distance2(x0):
                dx=vx-x0
                lam=np.clip((-x0*dx+py*vy)/(dx**2+vy**2),0.,1.)
                return (x0+lam*dx)**2+(py-lam*vy)**2
            geom=K*np.where(inside,0.,np.minimum(py**2,np.minimum(edge_distance2(ay),edge_distance2(by))))
            close(p,geom)
            p=geom
            close((1-K)*g-(F-C),a+b+p)
            assert min(np.min(x) for x in [a,b,p,F-C])>=-1e-10
            miss=Kr*g-(D-F)>1e-10
            assert int(miss.sum())==int(old['false_bound'])
            for label,term in zip(('angle','sequential','joint'),(K,(D-S)/g,(D-F)/g)):
                close(term.sum(),float(old[label+'_sum']),1e-5)
            def stat(ix):
                v={'n':int(ix.sum())}
                if not v['n']:return v
                v.update(angle=100*K[ix].mean(),refit=100*(a[ix]/g[ix]).mean(),
                         rank=100*(b[ix]/g[ix]).mean(),plane=100*(p[ix]/g[ix]).mean(),
                         joint=100*((D[ix]-F[ix])/g[ix]).mean(),
                         pooled_gain_ratio=100*(D[ix]-F[ix]).sum()/g[ix].sum(),
                         inside=int(inside[ix].sum()),median_error=float(np.median((F-C)[ix])),
                         p95_error=float(np.percentile((F-C)[ix],95)))
                close(sum(v[k] for k in ['angle','refit','rank','plane']),v['joint'])
                return v
            summary.append(dict(catalog=cat,setting=s,**stat(np.ones(len(raw),dtype=bool))))
            for bit,lab in enumerate(('A winner','Reference label','RT best rival to label','RT winner','C winner')):
                record=stat((role.astype(int)&(1<<bit))>0)
                if record['n']>0: roles.append(dict(catalog=cat,setting=s,role=lab,**record))
            m=arr['margins_'+name]
            assert m.shape==(n,4) and np.isfinite(m).all()
            assert np.min(np.diff(m,axis=1))>=-1e-10
            passed=(m>1e-10).sum(0)
            ev=[z for z in events if z['catalog']==cat and z['setting']==s]
            assert n-passed[-1]==len(ev)==int(rec['switch'])
            assert sum(int(z['correct_C']) for z in ev)==int(rec['fixes'])
            assert sum(int(z['correct_RT']) for z in ev)==int(rec['losses'])
            close(np.sort(m[m[:,3]<=1e-10,3]),sorted(-float(z['gap_C']) for z in ev))
            stages.append(dict(catalog=cat,setting=s,n=n,angle=int(passed[0]),after_refit=int(passed[1]),
                               after_rank=int(passed[2]),after_plane=int(passed[3]),changed=len(ev)))
    assert sum(q['n'] for q in summary)==210935
    assert sum(q['n'] for q in stages)==50526
    for s in ['full','cap10']:
        panel=[q for q in summary if q['setting']==s]
        assert len(panel)==8
        sel=[q for q in stages if q['setting']==s]
        def avg(k):return mean(q[k] for q in panel)
        def count(k):return sum(q[k] for q in sel)
        print(s,'n',sum(q['n'] for q in panel),'interior',sum(q['inside'] for q in panel))
        print('  angle + refit + ranking + feasibility = joint (%)',*[round(avg(k),7) for k in ('angle','refit','rank','plane','joint')])
        print('  average gain-weighted %',round(avg('pooled_gain_ratio'),6))
        print('  n and cumulative margin passes, then changes',*[count(k) for k in ('n','angle','after_refit','after_rank','after_plane','changed')])
    table('decomposition.csv',summary)
    table('strata.csv',roles)
    table('margin_stages.csv',stages)
    print('PASS: eight catalogs, two registration settings, three slack terms and label changes.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    main()
