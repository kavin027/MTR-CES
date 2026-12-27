"""Replay how anchored cost attainment translates into changes to the intent decision."""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from risk106 import replay as risk

CATALOGS = ('BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS','ACID')
METHODS = ('FT','I','N')
PRED = ('R','I','N','FT','FS')
GROUPS = ('RT_only','X_only','both','neither','all')
B = 10000
EPS = 1e-10


def read(path):
    with (ROOT/path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def paired(strata,d,rng):
    """Replay original joint draws and split every paired effect into four cells."""
    n = len(d['m_A'])
    totals = np.zeros((B+1,3,5), dtype=np.int64)
    pop = Counter()
    for i in sorted(strata):
        rows = sorted(strata[i], key=lambda r:r['pattern'])
        counts = np.array([int(r['count']) for r in rows])
        ix = np.array([[int(c) for c in r['pattern']] for r in rows])
        assert ix.shape==(len(rows),15)
        assert len(set(r['pattern'] for r in rows))==len(rows)
        for r,b in zip(rows,ix):
            a = int(r['anchor_correct'])
            m = int(r['count'])
            assert 0<=a<=m
            h = tuple(b[:4])+tuple(b[10:14])
            pop[(1,*h)] += a
            pop[(0,*h)] += m-a
        size = int(sum(counts))
        copies = np.empty((B+1,len(rows)),dtype=np.int64)
        copies[0] = counts
        copies[1:] = rng.multinomial(size,counts/size,size=B) if len(rows)>1 else size
        signs = []
        for x in METHODS:
            j = PRED.index(x)
            rt,xt = ix[:,10],ix[:,10+j]
            diff = ix[:,0]-ix[:,j]
            masks = [rt*(1-xt),(1-rt)*xt,rt*xt,(1-rt)*(1-xt)]
            signs.extend([mask*diff for mask in masks]+[diff])
        totals += (copies@np.array(signs).T).reshape(B+1,3,5)
    # Match the pooled joint histogram, never the order of the two input files.
    reference = Counter(zip(d['correct_A'],*[d['correct_'+k] for k in PRED[:4]],
                            *[d['u_'+k]<=EPS for k in PRED[:4]]))
    assert pop==reference
    assert np.array_equal(totals[:,:,:4].sum(2),totals[:,:,4])
    return totals, n


def get_flags(d,x):
    risk.check_scores(d)
    a,r,f = d['m_A'], d['correct_R'], d['correct_'+x]
    u,v = d['u_R'],d['u_'+x]
    nu,nx = d['nu_R'],d['nu_'+x]
    mr,mx = d['m_R'],d['m_'+x]
    p,q = v-u,nx-nu
    fix,harm = r&~f,~r&f
    same = d['sameR_'+x]
    switch = d['switchR_'+x]
    np.testing.assert_allclose(mr,mx+p-q,atol=1e-12,rtol=0)
    assert np.all(np.minimum.reduce([d['gap_A'],d['gap_R'],d['gap_'+x]])>EPS)
    assert np.all(r==(mr>0)) and np.all(f==(mx>0))
    assert not np.any((a>EPS)&(u<=EPS)&~r)
    assert not np.any((a>EPS)&(v<=EPS)&~f)
    assert np.array_equal(harm,(mx>0)&(q>mx+p))
    assert np.array_equal((a<0)&harm,(a<0)&(nx-v>abs(a))&(abs(a)>nu-u))
    assert np.array_equal((a<0)&fix,(a<0)&(nu-u>abs(a))&(abs(a)>nx-v))
    both = (u<=EPS)&(v<=EPS)
    assert not np.any(both&(a>0)&(fix|harm))
    if x=='FT' and np.any(both&(fix|harm)):
        assert abs(p[both&(fix|harm)]).max() < 1e-12
        assert abs(q[both&(fix|harm)]).min() > EPS
    return dict(n=np.ones(len(a),bool),same=same,fix=fix,harm=harm,wrong_change=~same&~fix&~harm,
                A_wrong=a<0,fix_A_wrong=fix&(a<0),harm_A_wrong=harm&(a<0),
                harm_same_rival=harm&~switch,harm_rival_hit=harm&(nu<=EPS),
                harm_same_rival_hit=harm&~switch&(nu<=EPS),
                harm_own_better=harm&(p>EPS),harm_own_better_same_rival=harm&(p>EPS)&~switch,
                fix_same_rival=fix&~switch,fix_rival_hit=fix&(nu<=EPS))


def count(flags,mask):
    return {key:int(np.sum(value&mask)) for key,value in flags.items()}


def masks(d,x,tol):
    rt,xt = d['u_R']<=tol,d['u_'+x]<=tol
    return rt&~xt,~rt&xt,rt&xt,~rt&~xt,np.ones(len(rt),bool)


def pct(v):
    return float(np.percentile(v,2.5)),float(np.percentile(v,97.5))


def emit(file,rows):
    path=HERE/file
    if '--write' in sys.argv:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    released=read(path)
    assert len(released)==len(rows)
    for row,ref in zip(rows,released):
        assert row.keys()==ref.keys()
        for key,v in row.items():
            if isinstance(v,(str,int)):
                assert str(v)==ref[key],(key,v,ref[key])
            else:
                assert abs(float(ref[key])-v)<1e-9,(key,v,ref[key])


def main():
    assert hashlib.sha256((ROOT/'decision/strata.csv').read_bytes()).hexdigest()=='5f29d04b7225d4b8349c63eb21095a6dee772d9c09d4a311acc8a696bcaf6005'
    counts=defaultdict(lambda:defaultdict(list))
    for r in read('decision/strata.csv'):
        counts[r['setting'],r['catalog']][int(r['stratum'])].append(r)
    data = {(s,c):d for s,c,d in risk.panels()}
    assert len(data)==len(counts)==16 and set(data)==set(counts)
    assert sum(map(len,counts.values()))==782
    pairs = {(r['setting'],r['catalog'],r['method']):r for r in read('decision/pairs.csv')}
    rng=np.random.default_rng(10001)
    output,sensitivity,margins=[],[],[]
    for s in ('full','cap10'):
        by_cell = defaultdict(list)
        draws,sizes=[],[]
        for c in CATALOGS:
            d=data[s,c]
            b,n=paired(counts[s,c],d,rng)
            draws.append(b)
            sizes.append(n)
            a=np.abs(d['m_A'])
            near=a<=np.percentile(a,25)
            for j,x in enumerate(METHODS):
                flags=get_flags(d,x)
                for k,mask in enumerate(masks(d,x,EPS)):
                    row=count(flags,mask)
                    assert row['n']==sum(row[f] for f in ('same','fix','harm','wrong_change'))
                    assert row['fix']-row['harm']==b[0,j,k]
                    by_cell[j,k].append(row)
                for tol in (1e-12,1e-10,1e-8,1e-6,1e-4):
                    for k,mask in enumerate(masks(d,x,tol)[:4]):
                        sensitivity.append(dict(setting=s,catalog=c,X=x,tolerance=tol,group=GROUPS[k],
                                                **count(flags,mask)))
                for name,mask in (('low',near),('rest',~near)):
                    margins.append(dict(setting=s,catalog=c,X=x,band=name,**count(flags,mask)))
        size=np.array(sizes)
        assert size.sum()==25263
        tot=np.stack(draws)
        for j,x in enumerate(METHODS):
            for k,name in enumerate(GROUPS):
                group=by_cell[j,k]
                for cix,c in enumerate((*CATALOGS,'Mean8','Pooled')):
                    weights=np.zeros(8,dtype=float)
                    if c=='Mean8':
                        weights[:]=1/8
                    elif c=='Pooled':
                        weights[:]=size/size.sum()
                    else:
                        weights[cix]=1
                    stats={key:sum(row[key] for row,w in zip(group,weights) if w>0) for key in group[0]}
                    def weighted(key):
                        return 100*np.sum(np.array([r[key] for r in group])*weights/size)
                    share=weighted('n')
                    same=100*weighted('same')/share if share else ''
                    net=stats['fix']-stats['harm']
                    samples=(100*(tot[:,:,j,k]/size[:,None])*weights[:,None]).sum(0)
                    lo,hi=pct(samples[1:])
                    assert abs(samples[0]-weighted('fix')+weighted('harm'))<1e-10
                    if name=='all' and c!='Pooled':
                        ref=pairs[s,c,x]
                        for value,key in [(net,'all_net'),(samples[0],'all_pp'),(lo,'acc_lo'),(hi,'acc_hi')]:
                            assert abs(value-float(ref[key]))<1e-9,(c,x,name,key,value,ref[key])
                    row=dict(setting=s,catalog=c,X=x,group=name,total=int(size[weights>0].sum()),**stats,
                             mass_pct=share,same_pct=same,net=net,fix_pp=weighted('fix'),harm_pp=weighted('harm'),
                             delta_pp=samples[0],lo95_pp=lo,hi95_pp=hi)
                    output.append(row)
    emit('groups.csv',output)
    emit('tolerance.csv',sensitivity)
    emit('margin_bands.csv',margins)
    print('PASS. Anchored true-class costs and label transitions, 16 panels, 782 strata, 10,000 paired draws.')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python -B decision108/verify.py [--write] without -O.')
    main()
