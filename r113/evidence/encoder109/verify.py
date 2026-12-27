"""Cross-encoder decision decomposition. Requires only NumPy and Python 3.10+."""
from pathlib import Path
from collections import Counter
import csv,sys
import numpy as np

P=Path(__file__).resolve().parent
ENCODERS=('BGE','MPNet')
GROUPS=('RT_only','X_only','both','neither')
TOLS=(1e-12,1e-10,1e-8,1e-6,1e-4)
def read(s):
    with (P/s).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def check(name,rows):
    if '--write' in sys.argv:
        with (P/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    released=read(name)
    assert len(rows)==len(released)
    for rec,ref in zip(rows,released):
        assert rec.keys()==ref.keys()
        for k,v in rec.items():
            if isinstance(v,(int,str,np.integer)):assert str(v)==ref[k]
            else:assert abs(v-float(ref[k]))<1e-10

def run():
    if not __debug__:raise RuntimeError('Run without -O')
    ref=read('../coverage/sensitivity.csv')
    tolref={(r['catalog'],r['setting'],float(r['tolerance']),r['group']):r for r in read('../decision108/tolerance.csv') if r['X']=='FT'}
    over=[];sweep=[];changes=[];costs=[]
    with np.load(P/'matches.npz',allow_pickle=False) as data:
        for cat,n in (('BANKING77',3080),('HWU64',1076)):
            for setting in ('full','cap10'):
                Z=data[cat+'-'+setting]
                assert Z.shape==(n,28) and np.isfinite(Z).all()
                info=[]
                for enc,B in zip(ENCODERS,np.hsplit(Z,2)):
                    ids=dict(catalog=cat,setting=setting,encoder=enc)
                    NE,NT,RE,RT,FT,A=[v.astype(int) for v in B[:,:6].T]
                    hits=B[:,:4].astype(int)
                    assert np.isin(B[:,[0,1,2,3,4,5,12,13]],(0,1)).all()
                    old=Counter({tuple(int(r[z]) for z in ('NE','NT','RE','RT')):int(r['n']) for r in ref if
                            (r['study'],r['dataset'],r['setting'],r['variant'])==('encoder',cat,setting,enc)})
                    assert Counter(tuple(r) for r in hits)==old
                    own,wrong=B[:,6:9],B[:,9:12]
                    m=wrong-own
                    assert (m>0).astype(int).tolist()==B[:,3:6].tolist()
                    assert np.min(abs(m))>1.e-10
                    assert min(own.min(),wrong.min())>=-1.e-10
                    assert max(own.max(),wrong.max())<=4+1.e-10
                    u=own[:,:2]-own[:,[2]]
                    v=wrong[:,:2]-wrong[:,[2]]
                    assert min(u.min(),v.min())>-1.e-10
                    np.testing.assert_allclose(m[:,:2],m[:,[2]]+v-u,rtol=0,atol=1.e-12)
                    samej,samep=B[:,12].astype(bool),B[:,13].astype(bool)
                    diff=RT-FT
                    assert np.array_equal(samep,((RT+FT)==2)|(((RT+FT)==0)&samej))
                    row=dict(**ids,n=n,RT=int(RT.sum()),NT=int(NT.sum()),FT=int(FT.sum()),A=int(A.sum()),
                             RT_NT=100*(RT-NT).mean(),RT_FT=100*diff.mean(),interaction_n=int((RT-RE-NT+NE).sum()),interaction_pp=100*(RT-RE-NT+NE).mean())
                    for eps in TOLS:
                        ok1,ok2=(u<=eps).T
                        grp=np.select([ok1&~ok2,~ok1&ok2,ok1&ok2],[0,1,2],default=3)
                        if eps==1.e-10:info.append((grp,diff))
                        assert not ((m[:,2]>eps)&ok1&(RT==0)).any()
                        assert not ((m[:,2]>eps)&ok2&(FT==0)).any()
                        for j,g in enumerate(GROUPS):
                            sel=grp==j
                            r=dict(**ids,tolerance=eps,group=g,n=int(sel.sum()),share_pct=100*sel.mean(),same=int(sum(sel&samep)),
                               fix=int(sum(sel&(diff>0))),harm=int(sum(sel&(diff<0))),delta_pp=100*(diff*sel).mean(),
                               A_wrong=int(sum(sel&(A==0))),harm_same_rival=int(sum(sel&(diff<0)&samej)),fix_same_rival=int(sum(sel&(diff>0)&samej)))
                            sweep.append(r)
                            if enc=='BGE':
                                o=tolref[cat,setting,eps,g]
                                for k in ('n','same','fix','harm','A_wrong','harm_same_rival','fix_same_rival'):
                                    assert r[k]==int(o[k]), (cat,setting,eps,g,k,r[k],o[k])
                            if eps==1.e-10 and j in (0,2):
                                row.update({g+'_'+k:r[k] for k in ('n','share_pct','fix','harm','delta_pp')})
                    over.append(row)
                    for label,vec in zip(('own_RT','own_FT','own_A','u_RT','u_FT','m_A','m_RT','m_FT'),(*own.T,*u.T,m[:,2],m[:,0],m[:,1])):
                        q=np.percentile(vec,[5,25,50,75,95])
                        costs.append(dict(**ids,cost=label,p05=q[0],p25=q[1],p50=q[2],p75=q[3],p95=q[4]))
                (a,x),(b,y)=info
                for i,g in enumerate(GROUPS):
                    for j,h in enumerate(GROUPS):
                        mask=(a==i)&(b==j)
                        r=dict(catalog=cat,setting=setting,BGE=g,MPNet=h,n=int(mask.sum()))
                        for e,z in zip(ENCODERS,(x,y)):
                            r[e+'_fix']=int(sum(mask&(z>0)))
                            r[e+'_loss']=int(sum(mask&(z<0)))
                        changes.append(r)
                assert sum(r['n'] for r in changes[-16:])==n
    check('comparison.csv',over)
    check('tolerances.csv',sweep)
    check('quantiles.csv',costs)
    check('moves.csv',changes)
    print('PASS cross-encoder audit for BANK and HWU, all eight panels and paired migrations.')
if __name__=='__main__':run()
