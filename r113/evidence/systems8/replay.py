"""Rebuild the eight-dataset system comparison from joint outcomes and single-call times.
Running without --write checks the frozen files, without model inference or training.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean, median
import csv, sys, io, math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

HERE = Path(__file__).resolve().parent
catalogs = dict(BANKING77='BANK',HWU64='HWU',SNIPS='SNIPS',QIC='QIC',
                Curekart='Cure',SOFMattress='SOF',MICCS='MICCS',ACID='ACID')
extra = ('MICCS','ACID')
methods = ('RT','SCA','InCA','DLNR')
settings = ('full','cap10')
panels = [(t,b) for b in settings for t in list(catalogs)[:6]] + [(t,b) for b in settings for t in extra]

def read(f):
    with (HERE/f).open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))

def save(name,rows,write):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    p=HERE/name
    if write: p.write_text(out.getvalue(),encoding='utf8',newline='')
    assert p.read_text(encoding='utf8')==out.getvalue(),name

def dec(x,n=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))

def grouped(rows):
    out=defaultdict(list)
    for r in rows:out[r['task'],r['budget']].append(r)
    return out

def marginal(rows,keys):
    d=Counter()
    for r in rows:
        assert int(r['n'])>0
        d[tuple(int(r[k]) for k in keys)]+=int(r['n'])
    return d

def timed_rows(files):
    ms={}
    for f in files:
        for r in read(f):
            key=(r['task'],r['budget'],r['method'],int(r['row']),int(r['pass']))
            assert key not in ms
            v=float(r['ms'])
            assert math.isfinite(v) and v>0
            ms[key]=v
    return ms

def run(write=False):
    if not __debug__:raise SystemExit('Use Python without -O')
    dist=grouped(read('../external/external.csv')+read('extra_external.csv'))
    aug=grouped(read('fallback_counts.csv')+read('extra_joint.csv'))
    assert set(dist)==set(aug)==set(panels)
    past={(r['task'],r['budget'],r['vs']):r for r in read('../external/systems.csv')}
    assert len(past)==36
    ms=timed_rows(['../external/timing.csv','extra_timing.csv'])
    flags={}
    for r in read('../external/timing_match.csv')+read('extra_timing_match.csv'):
        key=(r['task'],r['budget'],r['method'],int(r['row']),int(r['pass']))
        assert key not in flags and r['agrees'] in ('0','1')
        flags[key]=int(r['agrees'])
    assert len(ms)==24576 and set(ms)==set(flags)
    geom={(r['task'],r['setting']):r for r in read('../matched8/panels.csv') if r['method']=='CES'}
    ref={(r['catalog'],r['setting'],r['method']):r for r in read('../decision/performance.csv')}
    R=np.random.default_rng(4801)
    scores=[];pairs=[];sensitivity=[];am=[]
    sizes=Counter()
    for t,b in panels:
        v=dist[t,b];u=aug[t,b];n=sum(int(r['n']) for r in v);sizes[b]+=n
        assert n==int(geom[t,b]['n'])
        for r in v:
            assert all(r[k] in ('0','1') for k in (*methods,'valid'))
            assert int(r['DLNR'])<=int(r['valid']) and int(r['n'])>0
        for r in u:assert r['FT'] in ('0','1')
        assert marginal(v,['stratum','RT','DLNR','valid'])==marginal(u,['stratum','RT','DLNR','valid'])
        if t in extra:
            assert marginal(v,['stratum',*methods,'valid'])==marginal(u,['stratum',*methods,'valid'])
        correct={m:sum(int(r['n'])*int(r[m]) for r in v) for m in methods}
        assert correct['RT']==int(geom[t,b]['correct'])==int(ref[t,b,'R']['correct'])
        assert sum(int(r['n'])*int(r['FT']) for r in u)==int(ref[t,b,'FT']['correct'])
        pos=np.linspace(0,n-1,128,dtype=int).tolist()
        timings={}
        short=catalogs[t]
        for m in methods:
            z=np.array([[ms[t,b,m,i,p] for i in pos] for p in range(3)])
            tm=float(np.percentile(np.median(z,axis=0),95))
            timings[m]=tm
            changes=sum(1-flags[t,b,m,i,p] for i in pos for p in range(3))
            if m=='RT':assert changes==0
            scores.append(dict(setting=b,catalog=short,system=m,n=n,correct=correct[m],
                acc_pct=dec(Decimal(100)*correct[m]/n),p95_ms=dec(tm,1),p95_detail=dec(tm,7),
                changed=changes,**{f'pass{p+1}_p95':dec(np.percentile(z[p],95),4) for p in range(3)}))
        for m in methods[1:]:
            s=defaultdict(lambda:[0,0,0])
            for r in v:
                s[int(r['stratum'])][1+int(r['RT'])-int(r[m])]+=int(r['n'])
            loss,_,fix=map(int,np.sum(list(s.values()),axis=0))
            assert fix-loss==correct['RT']-correct[m]
            reps=np.zeros(10000)
            for h in sorted(s):
                a=np.array(s[h]); reps+=R.multinomial(int(a.sum()),a/a.sum(),len(reps))@[-1,0,1]
            pp=100*(fix-loss)/n
            lo,hi=np.percentile(100*reps/n,[2.5,97.5])
            if t not in extra:
                r=past[short,b,m]
                assert [int(r[k]) for k in ('n','rt','other','fixes','losses')]==[n,correct['RT'],correct[m],fix,loss]
                assert np.allclose([lo,hi,timings['RT'],timings[m]],[float(r[k]) for k in ('lo','hi','rt_ms','other_ms')],rtol=0,atol=1e-7)
            pairs.append(dict(task=short,budget=b,vs=m,n=n,rt=correct['RT'],other=correct[m],fixes=fix,
                losses=loss,pp=dec(pp,8),lo=dec(lo,8),hi=dec(hi,8),
                rt_ms=dec(timings['RT'],8),other_ms=dec(timings[m],8)))
        invalid=sum(int(r['n']) for r in u if int(r['valid'])==0)
        gained=sum(int(r['n']) for r in u if int(r['valid'])==0 and int(r['FT'])==1)
        assert 0<=gained<=invalid<=n
        fallback=correct['DLNR']+gained
        ff=sum(int(r['n']) for r in u if int(r['RT'])>int(r['DLNR'] if int(r['valid']) else r['FT']))
        fl=sum(int(r['n']) for r in u if int(r['RT'])<int(r['DLNR'] if int(r['valid']) else r['FT']))
        assert ff-fl==correct['RT']-fallback
        sensitivity.append(dict(task=short,budget=b,n=n,invalid=invalid,ft_fixes=gained,
            dlnr=correct['DLNR'],with_ft=fallback,rt=correct['RT'],rt_fixes=ff,rt_losses=fl,with_ft_pct=dec(100*fallback/n,7),
            rt_minus_fallback=dec(100*(correct['RT']-fallback)/n,8)))
        high=max(methods[1:],key=lambda m:correct[m])
        fast=min(methods[1:],key=lambda m:timings[m])
        am.append(dict(task=short,budget=b,most_accurate=high,
            pp=dec(100*(correct['RT']-correct[high])/n,8),fastest=fast,
            reduction_pct=dec(100*(1-timings['RT']/timings[fast]),7),
            faster=int(timings['RT']<timings[fast]),faster_alt=int(float(geom[t,b]['text'])<timings[fast]),
            alt_rt_ms=dec(geom[t,b]['text'],7),best_with_fallback=int(correct['RT']>max(correct[high],fallback))))
    assert sizes==dict(full=25263,cap10=25263)
    assert len(scores)==64 and len(pairs)==48
    orig={(r['setting'],r['catalog'],r['system']):r for r in read('../external/table5.csv')}
    for r in scores:
        if r['catalog'] in extra:continue
        base=orig[r['setting'],r['catalog'],r['system']]
        for k in base:assert str(r[k])==base[k],(r,k)
    # Validate the two earlier six-dataset fallback totals with the frozen marginal files.
    for b,expect in zip(settings,[(230,195),(260,178)]):
        old=[r for r in sensitivity if r['budget']==b and r['task'] not in extra]
        assert (sum(z['invalid'] for z in old),sum(z['ft_fixes'] for z in old))==expect
    for name,rows in [('table5.csv',scores),('systems.csv',pairs),('sensitivity.csv',sensitivity),('contrasts.csv',am)]:
        save(name,rows,write)
    for b in settings:
        xx=[r for r in am if r['budget']==b]
        gg=[r for r in sensitivity if r['budget']==b]
        print(b,'leads on accuracy and P95',sum(float(r['pp'])>0 for r in xx),sum(r['faster'] for r in xx),
              'mean gain',dec(fmean(float(r['pp']) for r in xx)),
              'median relative reduction',dec(median(float(r['reduction_pct']) for r in xx),1),
              'lead over fallback',dec(fmean(float(r['rt_minus_fallback']) for r in gg)))
    print('PASS Table 5, 16 panels, 64 accuracy/P95 pairs, 24,576 calls, 48 paired comparisons.')
    return scores,pairs,sensitivity,am

if __name__=='__main__':
    run('--write' in sys.argv)

