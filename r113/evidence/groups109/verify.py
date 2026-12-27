"""Reproduce paired fixed-group statistics from released, text-free numerical evidence."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from decision108 import verify as prior
from risk106 import replay as risk

CATS=prior.CATALOGS
NBOOT=prior.B
EPS=prior.EPS
GROUPS=('RT_only','FT_only','both','neither','all_RT_hits','all')
SETS=('full','cap10')


def save(name,rows):
    if '--write' in sys.argv:
        with (HERE/name).open('w',encoding='ascii',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    old=prior.read(HERE/name)
    assert len(old)==len(rows)
    for d,r in zip(rows,old):
        assert list(d)==list(r)
        for k,val in d.items():
            if isinstance(val,str):
                assert val==r[k]
            elif isinstance(val,(int,np.integer)):
                assert val==int(r[k])
            else:
                assert abs(float(r[k])-val)<1e-9,(name,k,val,r[k])


def bootstrap(strata,rng):
    # Exactly the paired multinomial draws used for the published RT-FT
    # comparison. Each 15-bit pattern carries the *original* fit flags.
    total=np.zeros((NBOOT+1,6,2),np.int64)
    for key in sorted(strata):
        rows=sorted(strata[key],key=lambda x:x['pattern'])
        cnt=np.array([int(x['count']) for x in rows])
        size=int(cnt.sum())
        ix=np.array([[int(t) for t in x['pattern']] for x in rows])
        assert ix.shape==(len(rows),15)
        delta=ix[:,0]-ix[:,3]
        r,f=ix[:,10],ix[:,13]
        flags=np.column_stack([r*(1-f),(1-r)*f,r*f,(1-r)*(1-f),r,np.ones_like(r)])
        draws=np.empty((NBOOT+1,len(rows)),np.int64)
        draws[0]=cnt
        draws[1:]=rng.multinomial(size,cnt/size,size=NBOOT) if len(rows)>1 else size
        total[:,:,0]+=draws@flags
        total[:,:,1]+=draws@(flags*delta[:,None])
    assert np.array_equal(total[:,:4].sum(1),total[:,5])
    assert np.array_equal(total[:,0]+total[:,2],total[:,4])
    return total


def complete(s,c,d,links,winners,archive):
    key=c+'-'+s
    imp=winners[key]
    margin=archive['margins_'+key]
    n=len(d['m_A'])
    assert len(imp)==n and margin.shape==(n,4) and min(imp)>=-EPS
    # Remove the observed winner improvement from the four margin tests.
    conservative=margin-imp[:,None]
    passes=(conservative>EPS).sum(0)
    assert np.all(passes<=(margin>EPS).sum(0))
    eq=(margin[:,3]<=EPS)
    assert len(links)==eq.sum()
    np.testing.assert_allclose(sorted(-margin[eq,3]),sorted(float(r['gap_C']) for r in links),rtol=0,atol=1.e-12)
    hit=np.zeros(n,bool)
    cc=d['correct_R'].copy()
    for row in links:
        # A combination of five anonymous score fields identifies exactly one
        # row within the corresponding catalog and registration setting.
        idx,=np.flatnonzero(np.logical_and.reduce([d[k]==float(row[k]) for k in ['m_A','m_R','m_FT','u_R','u_FT']]))
        assert not hit[idx] and int(cc[idx])==int(row['correct_RT'])
        hit[idx]=True
        cc[idx]=bool(int(row['correct_C']))
        assert -EPS<=float(row['u_C'])<=float(row['u_R'])+EPS
        assert not (cc[idx] and d['correct_R'][idx])
    return hit,cc,dict(setting=s,catalog=c,n=n,angle=passes[0],after_refit=passes[1],
                      after_rank=passes[2],after_plane=passes[3])


def masks(d):
    r,f=d['u_R']<=EPS,d['u_FT']<=EPS
    return r&~f,~r&f,r&f,~r&~f,r,np.ones_like(r)


def band_rows(s,c,d):
    a=d['m_A']
    assert np.all(np.abs(a)>EPS)
    r=d['correct_R']
    f=d['correct_FT']
    for k,mask in enumerate(masks(d)):
        for name,sel in [('high',a>EPS),('small_pos',(a>0)&(a<=EPS)),('zero',a==0),
                         ('small_neg',(a<0)&(a>=-EPS)),('low',a < -EPS)]:
            v=mask & sel
            fixes,harms=int((v&r&~f).sum()),int((v&~r&f).sum())
            if name=='high':
                if k in (0,2,4):assert not harms
                if k in (1,2):assert not fixes
            yield dict(setting=s,catalog=c,group=GROUPS[k],band=name,n=int(v.sum()),fixes=fixes,losses=harms,
                       FT_correct=int((v&f).sum()),RT_correct=int((v&r).sum()))


def results(s,stats,draws,counts):
    size=np.array([x['n'] for x in stats[5]])
    assert size.sum()==25263
    for cat in (*CATS,'Mean8','Pooled',*('omit_'+x for x in CATS)):
        w=np.ones(8)
        if cat in CATS:w=(np.arange(8)==CATS.index(cat)).astype(float)
        if cat=='Pooled':w=size.copy()
        if cat.startswith('omit_'):w[CATS.index(cat[5:])]=0
        w=w/w.sum()
        take=w>0
        # Weighted group shares are re-estimated on every bootstrap draw.
        sample=np.einsum('abcd,a->bcd',draws,100*w/size)
        assert np.max(abs(sample[:,0]+sample[:,2]-sample[:,4]))<1e-10
        assert np.max(abs(sample[:,:4].sum(1)-sample[:,5]))<1e-10
        def pct(x):return tuple(float(t) for t in np.percentile(x[1:],[2.5,97.5]))
        for j,group in enumerate(GROUPS):
            cells=stats[j]
            out={k:sum(row[k] for row,wj in zip(cells,w) if wj) for k in cells[0]}
            def weighted(k):return np.sum(np.array([row[k] for row in cells])*100*w/size)
            share,pp=sample[:,j].T
            assert abs(share[0]-weighted('n'))<1e-9
            assert abs(pp[0]-weighted('fix')+weighted('loss'))<1e-9
            a,b=pct(pp)
            if j!=4 and not cat.startswith('omit_'):
                original=counts[s,cat,prior.GROUPS[4 if j==5 else j]]
                for field,value in [('n',out['n']),('mass_pct',share[0]),('delta_pp',pp[0]),('lo95_pp',a),('hi95_pp',b)]:
                    assert abs(value-float(original[field]))<1e-9,(field,value,original[field])
            cond=100*pp[0]/share[0] if share[0]>0 else ''
            # Sparse groups within one catalog can be empty in resamples.
            # Release intervals only where the ratio is defined for every draw.
            low,high=pct(100*pp/share) if np.all(share>0) else ('','')
            bound=weighted('changed')
            c_pp=weighted('C_fix')-weighted('C_loss')
            assert abs(c_pp-pp[0])<=bound+1e-10
            if j==2 and cat in ('Mean8','Pooled'):assert pp[0]<0 and c_pp<0
            yield dict(setting=s,catalog=cat,group=group,total=int(size[take].sum()),**out,
                pooled_net=out['fix']-out['loss'],pooled_C_net=out['C_fix']-out['C_loss'],
                share_pct=share[0],RT_pp=pp[0],RT_lo=a,RT_hi=b,condition_pp=cond,condition_lo=low,condition_hi=high,
                C_pp=c_pp,C_minus_RT=c_pp-pp[0],change_bound_pp=bound)


def scales(s,c,d):
    r=d['correct_R']
    f=d['correct_FT']
    for tol in (1.e-12,1.e-10,1.e-8,1.e-6,1.e-4):
        for group,mask in zip(GROUPS[:4],prior.masks(d,'FT',tol)[:4]):
            v=d['m_A'][mask]
            k=int(mask.sum())
            def cost_quantiles(field):
                return np.quantile(d[field][mask],[.1,.5,.9]) if k else ('','','')
            rp,rm,rq=cost_quantiles('u_R')
            fp,fm,fq=cost_quantiles('u_FT')
            yield dict(setting=s,catalog=c,tolerance=tol,group=group,n=k,
                       mass_pct=100*k/len(mask),fix=int((mask&r&~f).sum()),loss=int((mask&~r&f).sum()),
                       RT_pp=100*int((mask&r).sum()-(mask&f).sum())/len(mask),
                       margin_near=int((np.abs(v)<=tol).sum()),u_R_p10=rp,u_R_median=rm,u_R_p90=rq,
                       u_FT_p10=fp,u_FT_median=fm,u_FT_p90=fq)


def split_terms(aggregate):
    for name in ('Mean8','Pooled'):
        for group in GROUPS[:5]:
            a,b=[r for r in aggregate if r['catalog']==name and r['group']==group]
            assert a['setting']=='full' and b['setting']=='cap10'
            change=b['RT_pp']-a['RT_pp']
            mass=(b['share_pct']-a['share_pct'])*(a['condition_pp']+b['condition_pp'])/200
            rate=(a['share_pct']+b['share_pct'])*(b['condition_pp']-a['condition_pp'])/200
            assert abs(change-mass-rate)<1e-10
            yield dict(catalog=name,group=group,cap_minus_full_pp=change,share_term_pp=mass,conditional_term_pp=rate)


def main():
    assert hashlib.sha256((ROOT/'decision/strata.csv').read_bytes()).hexdigest()=='5f29d04b7225d4b8349c63eb21095a6dee772d9c09d4a311acc8a696bcaf6005'
    strata=defaultdict(lambda:defaultdict(list))
    for x in prior.read('decision/strata.csv'):
        strata[x['setting'],x['catalog']][int(x['stratum'])].append(x)
    assert sum(map(len,strata.values()))==782
    counts={(x['setting'],x['catalog'],x['group']):x for x in prior.read('decision108/groups.csv') if x['X']=='FT'}
    data={(s,c):d for s,c,d in risk.panels()}
    assert len(data)==16 and data.keys()==strata.keys()
    source=prior.read('angle108/changes.csv')
    links=prior.read(HERE/'links.csv')
    assert len(source)==len(links)==10
    paired_rows=defaultdict(list)
    for x,y in zip(source,links):
        assert all(x[k]==y[k] for k in x.keys()&y.keys())
        paired_rows[x['setting'],x['catalog']].append(dict(x,**y))
    rng=np.random.default_rng(10001)
    aggregate=[]; bands=[]; stages=[]; tolerances=[]
    with np.load(ROOT/'angle108/visits.npz',allow_pickle=False) as archive,np.load(HERE/'winner.npz',allow_pickle=False) as winners:
        for s in SETS:
            stats=defaultdict(list); draws=[]
            for c in CATS:
                d=data[s,c]
                risk.check_scores(d)
                hit,cc,passes=complete(s,c,d,paired_rows[s,c],winners,archive)
                stages.append(passes)
                bands.extend(band_rows(s,c,d))
                tolerances.extend(scales(s,c,d))
                draws.append(bootstrap(strata[s,c],rng))
                r,f=d['correct_R'],d['correct_FT']
                for k,mask in enumerate(masks(d)):
                    def count(z):return int((mask&z).sum())
                    row=dict(n=int(mask.sum()),fix=count(r&~f),loss=count(~r&f),C_fix=count(cc&~f),C_loss=count(~cc&f),
                             changed=count(hit),RT_to_C_fix=count(~r&cc),RT_to_C_loss=count(r&~cc),
                             RT_to_C_ww=count(hit&~r&~cc))
                    assert row['changed']==sum(row[k] for k in ('RT_to_C_fix','RT_to_C_loss','RT_to_C_ww'))
                    assert (row['n'],row['fix']-row['loss'])==tuple(draws[-1][0,k])
                    stats[k].append(row)
            aggregate.extend(results(s,stats,np.stack(draws),counts))
    for s in SETS:
        for row in aggregate:
            if row['setting']==s and row['catalog']=='Mean8':
                print(s,row['group'],row['n'],row['pooled_net'],row['changed'],'RT-FT %.6f [%.6f, %.6f], conditional %.6f [%.6f, %.6f], C-FT %.6f, bound %.6f' % tuple(row[k] for k in ('RT_pp','RT_lo','RT_hi','condition_pp','condition_lo','condition_hi','C_pp','change_bound_pp')))
    save('groups.csv',aggregate)
    save('tolerance.csv',tolerances)
    save('weighting.csv',list(split_terms(aggregate)))
    save('bands.csv',bands)
    save('angle_zero.csv',stages)
    print('PASS. Original RT/FT groups, exact completion, margin bands and 10,000 paired stratified replicates.')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python -B groups109/verify.py [--write] with assertions enabled.')
    main()
