"""Independent checks of the geometric examples, direction comparisons and budget controls."""
import csv, math, sys
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as F
import numpy as np
out=Path(__file__).resolve().parent
E=out.parent
if not __debug__:raise SystemExit('Run without -O')
def read(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def report(name,rows):
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='',encoding='ascii') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    current=read('controls109/'+name)
    assert len(rows)==len(current)
    for a,b in zip(current,rows):
        assert a.keys()==b.keys()
        for k,v in b.items():
            if isinstance(v,float):assert math.isclose(float(a[k]),v,rel_tol=0,abs_tol=1e-9)
            else:assert str(v)==a[k]
def example():
    q=(0,0,1)
    add=lambda u,v:tuple(a+b for a,b in zip(u,v))
    scale=lambda r,v:tuple(r*x for x in v)
    sub=lambda u,v:add(u,scale(-1,v))
    dot=lambda u,v:sum(a*b for a,b in zip(u,v))
    sq=lambda v:dot(v,v)
    def check(vertices,den,rt,ft,dc,df):
        V=[scale(F(1,den),v) for v in vertices]
        assert all(sq(x)==1 for x in V)
        a=V[0]
        assert all(sq(sub(q,a))<sq(sub(q,x)) for x in V[1:])
        def project(p):
            u,v=(sub(V[k],a) for k in p)
            r=sub(q,a)
            U,L,C=sq(u),sq(v),dot(u,v)
            H,J=dot(u,r),dot(v,r)
            t=(L*H-C*J)/(U*L-C*C)
            s=(U*J-C*H)/(U*L-C*C)
            assert min(1-t-s,t,s)>=0
            return add(a,add(scale(t,u),scale(s,v)))
        for mode,p,target in [('R',rt,dc),('F',ft,df)]:
            y=a
            used=[0]
            for j in p:
                scores={}
                for k,v in enumerate(V):
                    d=sub(v,y)
                    h=dot(sub(q,y),d)
                    if mode=='F':scores[k]=h
                    elif k not in used:scores[k]=max(0,h)**2/sq(d)
                assert scores[j]>max(x for k,x in scores.items() if k!=j)
                d=sub(V[j],y)
                step=dot(sub(q,y),d)/sq(d)
                assert 0<step<1
                y=add(y,scale(step,d))
                used.append(j)
            assert sq(sub(q,project(p)))==target
    dr,df=F(9,101),F(400,4547)
    check([(4,1,8),(-3,-6,6),(0,9,0),(-8,-4,1)],9,(1,2),(3,1),dr,df)
    assert 16*11+43**2==45**2
    assert df<2-2*F(43,45)==F(4,45)<dr
    # An exact positive scaling of every squared cost preserves ordering but puts
    # even the worst cost (at most 4s) inside any positive matching tolerance.
    s,tau=F(1,10**11),F(1,10**10)
    assert 4*s<tau and 0<s*(dr-df)<F(1,10**12)
    d0,d1=F(16,187),F(256,2547)
    check([(-2,-3,6),(2,6,3),(6,2,3),(3,6,2)],7,(1,2),(3,2),d0,d1)
    assert 3**2+6**2+22**2==23**2 and d0<F(2,23)<d1
    # Both rival projections are interior. Their norm and cosine follow
    # from the z-coordinate and the squared cost for q=(0,0,1).
    def factors(z,cost):
        r=math.sqrt(cost-1+2*z)
        return r,z/r
    r,t=factors(F(135,187),d0);u,v=factors(F(1795,2547),d1)
    angle=(t-v)*(u+r)
    length=(u-r)*(u+r-t-v)
    assert abs(angle+length-(d1-d0))<1e-12
    assert 0<length<angle<d1-F(2,23)<d1-d0
    print('PASS Appendix A reverse example, tolerance limit and angular counterexample.')
def support():
    w=read('controls109/witness.csv')
    data=read('decision/certificate.csv')
    assert all(int(a['active'])+int(a['already'])==int(a['n']) for a in data)
    summaries=[]
    for s in ('full','cap10'):
        for group in ('keep','omit','all'):
            part=[a for a in w if a['setting']==s and (group=='all' or a['s']==('1' if group=='keep' else '2'))]
            def count(**kw):
                return sum(int(a['n']) for a in part if all(int(a[k])==v for k,v in kw.items()))
            ref=next(a for a in read('support108/pooled.csv') if a['setting']==s and a['stratum']==group)
            assert count()==int(ref['n']) and count(psi=1)==int(ref['support'])
            if group=='all':
                assert count(independent=1)==int(next(a['indep'] for a in data if a['setting']==s and a['catalog']=='Mean8'))
            n=count(psi=1,independent=0)
            assert n==count(psi=1,independent=0,RT_is_A=1)
            def group_size(**kw):return count(psi=1,independent=0,**kw)
            result=dict(setting=s,group=group,n=count(),psi=count(psi=1),independent=count(independent=1),
                separates=n,IT_clears=group_size(independent_refit=1),IT_agrees=group_size(IT_is_A=1),
                changed=group_size(IT_is_A=0),fix=group_size(A_correct=1,IT_correct=0),
                loss=group_size(A_correct=0,IT_correct=1),both_wrong_changed=group_size(IT_is_A=0,A_correct=0,IT_correct=0))
            assert result['fix']+result['loss']+result['both_wrong_changed']==result['changed']
            if group=='all':print(result)
            summaries.append(result)
    report('support.csv',summaries)
def parser():
    audit=read('parser105/parser_audit.csv')
    assert sum(int(a['invalid']) for a in audit)==4115
    sysdata={(a['task'],a['budget'],a['vs']):a for a in read('parser105/systems.csv')}
    output=[]
    for s in ('full','cap10'):
        for sysname in ('SCA','InCA','DLNR'):
            part=[a for a in audit if a['budget']==s and a['method']==sysname]
            assert len(part)==8 and sum(int(r['n']) for r in part)==25263
            new=[];old=[]
            for a in part:
                comp=sysdata[a['task'],s,sysname]
                assert a['corrected_hits']==comp['other']
                assert int(a['original_hits'])+int(a['recovered_correct'])==int(a['corrected_hits'])
                new.append(int(comp['rt'])-int(a['corrected_hits']))
                old.append(int(comp['rt'])-int(a['original_hits']))
            pp=lambda x:100*sum(t/int(a['n']) for t,a in zip(x,part))/8
            r=dict(setting=s,external=sysname,**{k:sum(int(a[k]) for a in part) for k in ('invalid','unique','recovered_correct')},
                   native_pp=pp(old),resolved_pp=pp(new),native_net=sum(old),resolved_net=sum(new))
            assert r['native_net']-r['resolved_net']==r['recovered_correct']
            output.append(r)
            print(r)
    report('native.csv',output)
def robustness():
    # Each pattern codes RT,RE,NT,NE by equality. Zero is the original reference.
    changes=[]
    for a in read('controls109/labels.csv'):
        p=list(map(int,a['pattern']))
        scores=[int(p[0]==v)-int(p[1]==v)-int(p[2]==v)+int(p[3]==v) for v in range(17)]
        changes.extend([(scores[0],scores[0]-min(scores[1:]))]*int(a['n']))
    assert len(changes)==8800 and sum(u for u,_ in changes)==124
    z=np.array(sorted([v for u,v in changes],reverse=True)).cumsum()
    n=np.argmax(z>=124)+1
    assert z[n-2]<124<=z[n-1]
    print('MICCS Cap-10 minimum relabels',n,'total decreases',z[n-2:n])
def line():
    groups=defaultdict(list)
    margins=Counter()
    checks=Counter()
    for a in read('controls109/four.csv'):
        s,t,l=a['setting'],a['catalog'],int(a['stratum'])
        rt,b,line,h,fw,n=[int(a[k]) for k in ('RT','B4','Line4','H4','FW4','n')]
        groups[s,t,l].append([line,fw,n])
        margins[s,t,l,rt,b,line,h]+=n
        checks[s,t,rt,fw]+=n
    target=Counter()
    for a in read('fourth/counts.csv'):
        target[a['budget'],a['task'],int(a['label']),*map(int,[a[k] for k in ('MTR-CES','B4','Line4','H4')])]+=int(a['n'])
    assert margins==target
    expected=Counter()
    for a in read('decision/strata.csv'):
        k=a['pattern']
        expected[a['setting'],a['catalog'],int(k[0]),int(k[9])]+=int(a['count'])
    assert checks==expected
    rng=np.random.default_rng(10001)
    output=[]
    for s in ('full','cap10'):
        paths=np.zeros(10000)
        pp=0
        fix=loss=0
        for t in sorted({k[1] for k in groups}):
            items=[np.array(g) for (b,c,_),g in groups.items() if b==s and c==t]
            n=sum(u[:,2].sum() for u in items)
            for a in items:
                hits=a[:,0]-a[:,1];tot=a[:,2]
                fix+=tot[hits>0].sum()
                loss+=tot[hits<0].sum()
                pp+=100*(tot@hits)/(8*n)
                paths+=100*(rng.multinomial(tot.sum(),tot/tot.sum(),size=len(paths))@hits)/(8*n)
        lo,hi=np.quantile(paths,[.025,.975])
        output.append(dict(setting=s,Line4_minus_FW4=pp,low=lo,high=hi,fix=fix,loss=loss))
        print(output[-1])
    report('line.csv',output)
def barrier():
    data=read('controls109/barrier.csv')
    out=[]
    for s in ('full','cap10'):
        part=[r for r in data if r['setting']==s]
        def n(**kw):
            return sum(int(r['n']) for r in part if all(int(r[k])==v for k,v in kw.items()))
        t=next(r for r in read('decision108/groups.csv') if r['setting']==s and r['X']=='FT' and r['group']=='both' and r['catalog']=='Mean8')
        assert int(t['A_wrong'])==n()
        claim=dict(FT_ok=1,RT_ok=0)
        loss=n(**claim)
        assert loss==int(t['harm'])==n(**claim,no_repair=1)==n(**claim,RT_is_A=1)
        assert n(FT_ok=0,RT_ok=1)==int(t['fix'])
        for r in part:
            assert int(r['annotated_stage'])<=int(r['winner_stage'])
            if int(r['certified']):
                assert int(r['winner_stage'])<=1 and int(r['RT_is_A'])
            if int(r['annotated_stage'])<=2:
                assert int(r['no_repair']) and not int(r['RT_ok'])
        row=dict(setting=s,both_A_wrong=n(),FT_ok=n(FT_ok=1),loss=loss,
             **{'stage_'+str(v):n(**claim,annotated_stage=v) for v in range(4)},
             open_support=n(**claim,winner_stage=1,certified=1),
             cannot_repair=n(**claim,no_repair=1))
        print('Competition',row)
        out.append(row)
    report('stages.csv',out)
def means():
    raw=read('controls109/means.csv')
    data=defaultdict(list)
    marg=Counter();control=Counter()
    for a in raw:
        s,t,l=a['setting'],a['catalog'],int(a['label'])
        data[s,t,l].append([int(a[k]) for k in ('mean','RT','n')])
        marg[s,t,l,a['RT']]+=int(a['n'])
    for a in read('controls109/four.csv'):
        control[a['setting'],a['catalog'],int(a['stratum']),a['RT']]+=int(a['n'])
    assert marg==control
    rng=np.random.default_rng(10001)
    rows=[]
    for s in ('full','cap10'):
        scores=[];draws=[];count=0
        tasks=sorted({k[1] for k in data})
        assert len(tasks)==8
        for t in tasks:
            groups=[np.array(g) for (u,v,l),g in data.items() if u==s and v==t]
            n=sum(g[:,2].sum() for g in groups)
            count+=n
            total=np.zeros((2,2))
            bt=np.zeros((10000,2))
            for g in groups:
                hits,k=g[:,:2],g[:,2]
                w=100/np.array([n,k.sum()*len(groups)])
                total+=np.outer(w,k@hits)
                bt+=np.outer(rng.multinomial(k.sum(),k/k.sum(),size=len(bt))@(hits[:,1]-hits[:,0]),w)
            scores.append(total);draws.append(bt)
            rows.append(dict(setting=s,catalog=t,n=n,acc_mean=total[0,0],acc_RT=total[0,1],mr_mean=total[1,0],mr_RT=total[1,1]))
        assert count==25263
        avg=np.mean(scores,axis=0)
        interval=np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
        print(s,'mean / RT (accuracy, MR)',avg,'RT minus mean 95% CI',interval)
        rows.append(dict(setting=s,catalog='Mean8',n=count,acc_mean=avg[0,0],acc_RT=avg[0,1],mr_mean=avg[1,0],mr_RT=avg[1,1]))
        for i,name in enumerate(['lower','upper']):
            rows.append(dict(setting=s,catalog='RT_minus_mean_'+name,n=count,acc_mean='',acc_RT=interval[i,0],mr_mean='',mr_RT=interval[i,1]))
    report('mean_summary.csv',rows)
if __name__=='__main__':
    example();support();parser();robustness();line();barrier();means()
