"""Replay the direction and length split against anonymized anchored costs."""
import csv,gzip,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
if not __debug__: raise RuntimeError("Enable assertions")
here=Path(__file__).resolve().parent
eps=1e-10
def records(path):
    with gzip.open(path,'rt') as f:
        yield from csv.DictReader(f)
def read(path,cols):
    panels=defaultdict(list)
    for row in records(path):
        panels[row['catalog'],row['setting']].append(tuple(float(row[k]) for k in cols))
    return {k:np.array(sorted(v)) for k,v in panels.items()}
a=read(here/'geometry.csv.gz','m_A m_FT m_R u_FT u_R same_rival cost_switch r_yF t_yF r_yR t_yR r_jF t_jF r_jR t_jR'.split())
b=read(here.parent/'risk106/costs.csv.gz','m_A m_FT m_R u_FT u_R switchR_FT nu_FT nu_R'.split())
assert set(a)==set(b) and len(a)==16
def parts(r,t,R,T):
    assert np.all((r>eps)&(R>eps)&(r<=1+eps)&(R<=1+eps)&(abs(t)<=1+eps)&(abs(T)<=1+eps))
    length=(r-R)*(r+R-t-T)
    angle=(T-t)*(r+R)
    np.testing.assert_allclose(length+angle,r*r-R*R+2*(T*R-t*r),rtol=0,atol=1e-12)
    return length,angle
for panel in a:
    t=a[panel]
    u=b[panel]
    u[:,5]=1-u[:,5]
    u=np.array(sorted(map(tuple,u)))
    np.testing.assert_allclose(t[:,:6],u[:,:6],atol=1e-14,rtol=0)
    assert np.all(t[:,6]>=0)
    np.testing.assert_allclose(t[t[:,5]==1,6],0,rtol=0,atol=1e-12)
    dy=sum(parts(*t[:,7:11].T))
    dj=sum(parts(*t[:,11:].T))
    for left,right in [(dy,t[:,3]-t[:,4]),(dj+t[:,6],u[:,6]-u[:,7]),(dy-dj-t[:,6],t[:,2]-t[:,1])]:
        np.testing.assert_allclose(left,right,atol=1e-10,rtol=0)
rows=[]
for setting in ('full','cap10'):
    for catalog in ['Pooled']+sorted({d for d,s in a}):
        p=np.vstack([a[d,s] for d,s in a if s==setting and catalog in (d,'Pooled')])
        ma,mf,mr,uf,ur,same,sw=p[:,:7].T
        yl,yt=parts(*p[:,7:11].T)
        jl,jt=parts(*p[:,11:].T)
        own=(uf-ur)>eps
        rival=(jl+jt)>eps
        loss=(mf>0)&(mr<0)
        fix=(mf<0)&(mr>0)
        both=(uf<=eps)&(ur<=eps)
        mask=loss&both&(same==1)
        assert np.all((jl+jt)[mask]>eps)
        n=lambda m:int(m.sum())
        row=dict(catalog=catalog,setting=setting,total=len(p),true_improved=n(own),
                 true_cosine_worse=n(own&(yt< -eps)),true_length_dominant=n(own&(yl>yt)),true_length_adverse=n(own&(yl< -eps)),
                 old_rival_improved=n(rival),old_rival_cosine_worse=n(rival&(jt< -eps)),old_rival_length_dominant=n(rival&(jl>jt)),
                 fix=n(fix),loss=n(loss),same_rival_loss_both=n(mask),loss_rival_cosine_worse=n(mask&(jt< -eps)),loss_rival_direction_larger=n(mask&(jt>jl+eps)),loss_rival_length_dominant=n(mask&(jl>jt)),
                 fix_direction_net_positive=n(fix&(yt-jt>eps)),loss_direction_net_negative=n(loss&(yt-jt< -eps)))
        rows.append(row)
        if catalog=='Pooled':
            assert (len(p),n(own),n(mask))==((25263,17339,47) if setting=='full' else (25263,9271,71))
            print(row)
path=here/'length_direction.csv'
if '--write' in sys.argv:
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with path.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows]
print("PASS signed cost changes for 50,526 positions, true class, fixed competitor and rival switch.")
from collections import Counter
log=Counter()
places=defaultdict(set)
with (here.parent/'parser105/trace_flags.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        m=r['method']
        key=r['task'],r['budget'],r['row']
        log[m,key]+=1
        if r['native_same']=='0':
            places[m].add(key)
assert set(log.values())=={3} and len(log)==3*2048
assert {k:len(v) for k,v in places.items()}==dict(SCA=15,InCA=108,DLNR=133)
print('PASS distinct timing positions with a different native label.')
