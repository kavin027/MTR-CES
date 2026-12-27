"""Regenerate the two scalar inputs from authorized angle and outcome caches.
Use python -B reconstruct.py ANGLE_INPUTS OUTCOMES NEW_EMPTY_DESTINATION.
ANGLE_INPUTS has the per-panel NPZs produced by angle108/reconstruct.py.
OUTCOMES has the original numeric/*.npz and lock/outcomes.json.
The anonymous replay in verify.py requires neither local cache.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risk106 import replay as risk


def main(angles,labels,dest):
    dest.mkdir(parents=True,exist_ok=False)
    lock=json.loads((labels/'lock/outcomes.json').read_text(encoding='utf-8-sig'))['panels']
    saved={}
    switches=[]
    with np.load(ROOT/'angle108/visits.npz',allow_pickle=False) as v:
        for s,c,d in risk.panels():
            name=c+'-'+s
            ln=labels/'numeric'/(name+'.npz')
            assert hashlib.sha256(ln.read_bytes()).hexdigest()==lock[name]['hash']
            with np.load(ln,allow_pickle=False) as f,np.load(angles/(name+'.npz'),allow_pickle=False) as a:
                y,p,own,wrong,ids=[f[k] for k in ['y','pred','own','wrong','qid']]
                Z=a['Z']
                D,V=Z[:,:,2],Z[:,:,3]
                R,C=D.argmin(1),V.argmin(1)
                ix=np.arange(len(y))
                assert len(ix)==lock[name]['queries']==len(d['m_A'])
                assert len(np.unique(ids))==len(y)
                # Angle output preserves the source query order. Verify the same
                # positions via y, the anchored and RT labels, and RT scores.
                for a1,a2 in [(y,a['y']),(p[:,-1],a['A']),(R,p[:,0]),(R,a['rp']),(C,a['cp'])]:
                    np.testing.assert_array_equal(a1,a2)
                np.testing.assert_allclose(own[:,0],D[ix,y],atol=1.e-12,rtol=0.)
                rival=D.copy()
                rival[ix,y]=np.inf
                np.testing.assert_allclose(wrong[:,0],rival.min(1),atol=1.e-12,rtol=0.)
                assert np.min(D-V)>-1.e-10 and np.min(V[ix,y]-own[:,-1])>-1.e-10
                # Every original RT hit is also a C hit, without changing the groups.
                assert np.all((own[:,0]-own[:,-1]>1.e-10)|(V[ix,y]-own[:,-1]<=1.e-10))
                m,u=wrong-own,own-own[:,[-1]]
                def keys(mA,mR,mFT,uR,uFT):
                    return sorted(zip(mA,mR,mFT,uR,uFT))
                assert keys(m[:,-1],m[:,0],m[:,3],u[:,0],u[:,3])==keys(*(d[k] for k in ('m_A','m_R','m_FT','u_R','u_FT')))
                for i in ix[R!=C]:
                    switches.append(dict(catalog=c,setting=s,RT_old=D[i,R[i]],RT_new=D[i,C[i]],
                        m_A=m[i,-1],m_R=m[i,0],m_FT=m[i,3],u_R=u[i,0],u_FT=u[i,3],
                        u_C=V[i,y[i]]-own[i,-1],correct_RT=int(y[i]==R[i]),correct_C=int(y[i]==C[i])))
                # For each row the unknown incumbent improvement is a common
                # additive shift on every rival margin. Store only its value
                # in the order of the already released angle-margin vectors.
                imp=D[ix,R]-V[ix,R]
                edge_gain=Z[:,:,0]-V
                base=(1.-Z[:,:,5])*edge_gain
                a1=Z[:,:,1]-D
                a2=Z[:,:,4]-Z[:,:,1]
                adv=D-D[ix,R,None]+imp[:,None]
                vals=[]
                for term in (base,base-a1,base-a1-a2,D-V):
                    z=adv-term
                    z[ix,R]=np.inf
                    vals.append(z.min(1))
                margin=np.column_stack(vals)
                sort=np.lexsort(margin.T[::-1])
                np.testing.assert_allclose(margin[sort],v['margins_'+name],rtol=0.,atol=1.e-12)
                saved[name]=imp[sort]
    assert len(switches)==10 and len(saved)==16
    with (dest/'links.csv').open('w',encoding='ascii',newline='') as f:
        w=csv.DictWriter(f,list(switches[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(switches,key=lambda r:(r['setting'],r['catalog'],r['RT_old'])))
    np.savez_compressed(dest/'winner.npz',**saved)


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=4:raise SystemExit(__doc__)
    main(*map(Path,sys.argv[1:]))
