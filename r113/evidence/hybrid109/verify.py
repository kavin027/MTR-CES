"""Paired FT/RT score swaps and tests of fixed-rival direction sufficiency, offline."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,gzip,csv
import numpy as np
if not __debug__:raise RuntimeError('Run with assertions enabled')
HERE=Path(__file__).resolve().parent
EV=HERE.parent
EPS=1.e-10
KEY='m_A m_FT m_R u_FT u_R'.split()
CATS='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
def read(name,cols):
    panels=defaultdict(list)
    with gzip.open(EV/name,'rt',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            panels[row['setting'],row['catalog']].append(tuple(float(row[k]) for k in KEY+cols))
    for panel,rows in panels.items():
        # Coincident keys within a dataset/setting have identical payloads.
        # Sorting keeps all repeated occurrences at their original multiplicity.
        rows.sort()
        assert all(a[:5]!=b[:5] or a==b for a,b in zip(rows,rows[1:]))
        panels[panel]=np.array(rows)
    return panels
def load():
    g=read('mechanism108/geometry.csv.gz','same_rival cost_switch r_jF t_jF r_jR t_jR'.split())
    u=read('risk106/costs.csv.gz','nu_FT nu_R switchR_FT switchA_R switchA_FT correct_FT correct_R correct_A'.split())
    assert g.keys()==u.keys()=={(s,c) for s in ['full','cap10'] for c in CATS}
    for k in g:
        assert np.array_equal(g[k][:,:5],u[k][:,:5])
        assert np.array_equal(g[k][:,5],1-u[k][:,7])
    return {k:np.column_stack([g[k],u[k][:,5:]]) for k in g}
def unpack(p):
    ma,mf,mr,uf,ur,same,sw,rf,tf,rr,tr,nf,nr,changed,changeA_R,changeA_F,fok,rok,aok=p.T
    own=uf-ur
    rv=nf-nr
    # RT annotation with FT rivals / FT annotation with RT rivals
    mo=mf+own
    mj=mf-rv
    oj=mj+sw # same substitution restricted to the original FT rival
    d=(tr-tf)*(rr+rf)
    l=(rf-rr)*(rf+rr-tf-tr)
    df=2*rf*(tr-tf)
    dr=2*rr*(tr-tf)
    for a,b in [(mr,mo-rv),(mr,mj+own),(rv,d+l+sw),(d,(df+dr)*.5)]:
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-12)
    eq=same==1
    both=(uf<=EPS)&(ur<=EPS)
    good=ma>0
    f=mf>0
    r=mr>0
    loss=f&~r
    fix=~f&r
    assert np.array_equal(f,fok) and np.array_equal(r,rok) and np.array_equal(good,aok)
    oR=(changeA_R==0)&~good
    oF=(changeA_F==0)&~good
    return locals()

def save(name,values):
    path=HERE/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=values[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(values)
    with path.open('r',newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(values)
    for a,b in zip(rows,values):
        assert a.keys()==b.keys()
        for k,value in b.items():
            if isinstance(value,float):
                assert abs(float(a[k])-value)<1.e-12,(k,a[k],b[k])
            else:
                assert a[k]==str(value),(k,a[k],b[k])

def evaluate(setting,catalog,p,w,near,groups,events,direction):
    # w is each row's percentage-point weight for the primary equal-catalog estimand.
    x=unpack(p)
    (ma,mf,mr,mo,mj,oj,own,rv,good,f,r,fix,loss,eq,oR,oF,both,
     rf,tf,rr,tr,d,l,df,dr)=(x[k] for k in
      'ma mf mr mo mj oj own rv good f r fix loss eq oR oF both rf tf rr tr d l df dr'.split())
    meta=dict(setting=setting,catalog=catalog,N=len(p))
    gap=np.minimum.reduce([abs(k) for k in (mf,mr,mo,mj)])
    assert min(gap)>EPS and min(abs(oj))>EPS and min(abs(ma))>EPS
    strict=(gap>EPS)&((mo>0)==f)&((mj>0)==r)
    rev=both&(loss|fix)
    assert strict[rev].all()
    assert not np.any(rev&good)
    assert np.all(oR[both&loss]) and np.all(oF[both&fix])
    assert np.all(abs(own[rev])<1.e-12)
    assert not np.any((own>EPS)&both)
    count=lambda m:int(m.sum())
    opp=both&~good
    def ct(z):return count(opp&z)
    def pp(z):return float(np.sum(w[z]))
    # Sum signs on pooled counts and contributions separately.
    parts=[both&fix,both&loss&eq,both&loss&~eq]
    h=pp(parts[0])-pp(parts[1])-pp(parts[2])
    assert abs(h-float(np.sum(w[both]*(r.astype(int)-f.astype(int))[both])))<1.e-12
    assert near.shape==ma.shape
    groups.append(dict(**meta,both=count(both),both_A_wrong=count(opp),
                      same_FT_correct=ct(eq&f),same_loss=ct(eq&loss),
                      changed_FT_correct=ct(~eq&f),changed_loss=ct(~eq&loss),
                      same_FT_wrong=ct(eq&~f),same_fix=ct(eq&fix),
                      changed_FT_wrong=ct(~eq&~f),changed_fix=ct(~eq&fix),
                      same_loss_pp=-pp(parts[1]),changed_loss_pp=-pp(parts[2]),fix_pp=pp(parts[0]),
                      both_net_pp=h,all_loss=count(loss),all_same_loss=count(loss&eq),
                      all_improved_loss=count(loss&(own>EPS)),all_improved_same_loss=count(loss&eq&(own>EPS)),
                      near_n=count(near),near_reversal=count(near&(loss|fix)),rest_reversal=count(~near&(loss|fix))))
    for kind,z in [('fix',fix),('loss',loss)]:
        for relation,cmp in [('all',np.ones_like(f)),('same',eq),('changed',~eq)]:
            select=z&both&cmp
            cnt=lambda t:count(select&t)
            low=lambda t:float(np.min(t[select])) if select.any() else ''
            tie=gap==0
            boundary=(gap>0)&(gap<=EPS)
            unsupported=(gap>EPS)&~strict
            assert sum(cnt(v) for v in [tie,boundary,strict,unsupported])==count(select)
            events.append(dict(**meta,event=kind,competitor=relation,n=count(select),strict_rival=cnt(strict),
                               tie=cnt(tie),boundary=cnt(boundary),unsupported=cnt(unsupported),
                               true_only_flips=cnt((mo>0)!=f),rival_only_flips=cnt((mj>0)!=f),
                               jF_matches_A_winner=cnt(oF),jR_matches_A_winner=cnt(oR),
                               jF_RT_cost_beats_FT_true=cnt(oj<0),min_abs_F_margin=low(abs(mf)),
                               min_abs_R_margin=low(abs(mr)),min_abs_true_swap=low(abs(mo)),
                               min_abs_rival_swap=low(abs(mj)),min_abs_jF_gap=low(abs(oj)),
                               pp=(1 if kind=='fix' else -1)*pp(select)))
    # Direction numerator and length numerator at fixed endpoints.
    lf=(rf-rr)*(rf+rr-2*tf)
    lr=(rf-rr)*(rf+rr-2*tr)
    np.testing.assert_allclose(df+lr,rv-x['sw'],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(dr+lf,rv-x['sw'],rtol=0,atol=1.e-12)
    base=f&eq&(rv>EPS)
    assert np.all(base[both&loss&eq])
    for cohort,scope in [('both',both),('all_positive_true_swap',mo>EPS)]:
        for label,z in [('loss',~r),('retained',r)]:
            select=scope&base&z
            cnt=lambda t:count(select&t)
            dm=d>mo
            lm=l>mo
            bins=[cnt(dm&~lm),cnt(~dm&lm),cnt(dm&lm),cnt(~dm&~lm)]
            assert sum(bins)==count(select)
            if select.any():
                assert np.all(mo[select]>EPS)
                assert min(np.min(abs(test[select]-mo[select])) for test in (d,l,df,dr,lf,lr))>EPS
                if cohort=='both' and label=='loss':
                    assert bins[0]==count(select) and cnt(df>mo)==cnt(dr>mo)==count(select)
                    assert cnt(lf>mo)==cnt(lr>mo)==0
            direction.append(dict(**meta,cohort=cohort,outcome=label,n=count(select),
                                  d_only=bins[0],length_only=bins[1],both_separately=bins[2],
                                  neither_separately=bins[3],dir_at_rF=cnt(df>mo),dir_at_rR=cnt(dr>mo),
                                  length_at_tF=cnt(lf>mo),length_at_tR=cnt(lr>mo),
                                  d_exceeds_l=cnt(d>l),length_negative=cnt(l<0),d_crosses_negative_length=cnt(dm&(l<0))))
    if catalog=='All':
        assert len(p)==25263
        assert (count(both),ct(f),ct(loss),ct(fix),ct(loss&eq),ct(loss&~eq&(oj<0)))==(
            (6273,64,60,1,47,1) if setting=='full' else (14383,79,76,4,71,1))
        print(setting,groups[-1])
        print([r for r in direction if r['setting']==setting and r['catalog']=='All' and r['cohort']=='both'])

def main():
    data=load()
    groups,events,direction=[],[],[]
    for s in ['full','cap10']:
        arrays=[data[s,c] for c in CATS]
        weights=[np.full(len(v),12.5/len(v)) for v in arrays]
        bands=[np.abs(v[:,0])<=np.quantile(np.abs(v[:,0]),.25) for v in arrays]
        for c,p,w,near in zip([*CATS,'All'],[*arrays,np.vstack(arrays)],[*weights,np.hstack(weights)],
                              [*bands,np.hstack(bands)]):
            evaluate(s,c,p,w,near,groups,events,direction)
    with (EV/'decision108/groups.csv').open('r',encoding='utf-8-sig',newline='') as f:
        ref={(r['setting'],r['catalog']):r for r in csv.DictReader(f)
             if r['X']=='FT' and r['group']=='both'}
    for row in groups:
        all_cats=row['catalog']=='All'
        original=ref[row['setting'],'Mean8' if all_cats else row['catalog']]
        assert int(original['n'])==row['both']
        assert int(original['fix'])==row['same_fix']+row['changed_fix']
        assert int(original['harm'])==row['same_loss']+row['changed_loss']
        assert abs(row['both_net_pp']*(1 if all_cats else 8)-float(original['delta_pp']))<1.e-12
    save('opportunities',groups)
    save('swaps',events)
    save('direction',direction)
    print('PASS FT/RT hybrid decisions, anchored-error opportunities and fixed-rival direction thresholds.')

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):raise SystemExit('Run python -B verify.py [--write]')
    main()

