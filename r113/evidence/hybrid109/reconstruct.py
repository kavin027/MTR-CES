"""Optional cross-check using original class-cost arrays, absent from the release.
Run python -B hybrid109/reconstruct.py PATH_TO_AUTHORIZED_CACHE from evidence.
"""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
from verify import load,unpack,EPS

def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def main(base):
    scores=base/'CES-r100-budget'
    ids=base/'CES-r102-margin'
    def panels(file):
        return json.loads(file.read_text(encoding='utf-8-sig'))['panels']
    p=panels(scores/'lock/classify.json')
    y=panels(ids/'lock/outcomes.json')
    data=load()
    assert len(data)==len(p)==len(y)==16
    total=0
    for (setting,catalog),array in data.items():
        panel=catalog+'-'+setting
        a=scores/'tmp'/(panel+'.npz')
        b=ids/'numeric'/(panel+'.npz')
        assert digest(a)==p[panel]['file'] and digest(b)==y[panel]['hash']
        with np.load(a) as raw,np.load(b) as tags:
            out=raw['out']
            A=raw['A']
            R=out[:,:,0].copy()
            F=out[:,:,3].copy()
            ids_q,ell,original,rivals=tags['qid'],tags['y'],tags['pred'],tags['rival']
            assert len(ell)==len(array)==len(set(ids_q))
            ii=np.arange(len(ell))
            for k,mat in [(0,R),(3,F),(-1,A)]:
                assert np.isfinite(mat).all()
                assert np.array_equal(original[:,k],mat.argmin(1))
                assert np.array_equal(tags['own'][:,k],mat[ii,ell])
                wrong=mat.copy()
                wrong[ii,ell]=np.inf
                assert np.array_equal(rivals[:,k],wrong.argmin(1))
                assert np.array_equal(tags['wrong'][:,k],wrong.min(1))
            keys=(tags['wrong']-tags['own'])[:,[-1,3,0]]
            extra=(tags['own']-tags['own'][:,[-1]])[:,[3,0]]
        jF,jR,jA=rivals[:,3],rivals[:,0],rivals[:,-1]
        ordered=np.column_stack([keys,extra])
        order=np.lexsort(ordered[:,::-1].T)
        assert np.array_equal(ordered[order],array[:,:5])
        assert np.array_equal((jF==jR)[order],array[:,5])
        assert np.array_equal((R[ii,jF]-R[ii,jR])[order],array[:,6])
        assert np.array_equal((jA!=jR)[order],array[:,14])
        assert np.array_equal((jA!=jF)[order],array[:,15])
        # Explicit argmin in stored class order, independently of margin signs.
        x=unpack(array)
        for true,rival,key,best in [(R,F,'mo',jF),(F,R,'mj',jR)]:
            hybrid=rival.copy()
            hybrid[ii,ell]=true[ii,ell]
            pred=hybrid.argmin(1)
            strict=(hybrid[ii,best]-hybrid[ii,ell])[order]
            np.testing.assert_allclose(strict,x[key],rtol=0,atol=1.e-12)
            assert np.all(abs(strict)>EPS)
            assert np.array_equal(pred[order],np.where(x[key]>0,ell[order],best[order]))
        direct=(R[ii,jF]-F[ii,ell])[order]
        np.testing.assert_allclose(direct,x['oj'],rtol=0,atol=1.e-12)
        assert np.all(abs(direct)>EPS)
        total+=len(ell)
        print('PASS',panel,len(ell))
    assert total==50526
    print('PASS both hybrid argmins in catalog order and original-competitor comparisons.')

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise SystemExit('Pass one cache root with assertions enabled.')
    main(Path(sys.argv[1]))

