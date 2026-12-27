"""Rebuild corrected outcomes, paired intervals and the Table 5 timing ledger offline."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from collections import Counter,defaultdict
from statistics import fmean,median
import csv,io,math,sys
import numpy as np
from resolver import resolve

root=Path(__file__).resolve().parent
cats=dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split(),
              'BANK HWU SNIPS QIC Cure SOF MICCS ACID'.split()))
settings=('full','cap10')
ext=('SCA','InCA','DLNR')
methods=('RT',*ext)
groups=[(t,b) for span in (list(cats)[:6],list(cats)[6:]) for b in settings for t in span]
def read(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def num(x,p=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-p),rounding=ROUND_HALF_UP))
def emit(path,rr,write):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n')
    w.writeheader();w.writerows(rr)
    if write:(root/path).write_text(f.getvalue(),encoding='utf8',newline='')
    assert (root/path).read_text(encoding='utf8')==f.getvalue(),path
def test_resolver():
    u='__invalid__'
    assert resolve('A.',[('a','1')])==('1','recovered')
    assert resolve('A.',[('a','1'),('A','1')])==('1','recovered')
    assert resolve('X!',[('x','1'),('x.','2')])==(u,'ambiguous')
    assert resolve('?!',[('!','3')])==(u,'unresolved')
    assert resolve('查询。',[('查询','9')])==('9','recovered')
    for k in ['a b','a-b','explain a_b',None]:
        assert resolve(k,[('a_b','1')])==(u,'unresolved')

def classify(write):
    test_resolver()
    # Re-run the common resolver on the released, request-local equivalence keys.
    masked=read('invalid_keys.csv')
    assert len(masked)==4115
    public=Counter()
    for x in masked:
        cs=[z.split('=') for z in x['pairs'].split()]
        assert cs and all(len(v)==2 and int(v[1])>0 for v in cs)
        got,state=resolve(x['token'],cs)
        public[x['task'],x['budget'],x['method'],state,int(got==x['gold'])]+=1
    checks=Counter()
    atomic=read('outcomes.csv')
    panels=defaultdict(list)
    def project(src,cols):
        x=Counter()
        for z in src:
            x[z['task'],z['budget'],int(z['stratum']),*(int(z[q]) for q in cols)]+=int(z['n'])
        return x
    x=read('../external/external.csv')+read('../systems8/extra_external.csv')
    y=read('../systems8/fallback_counts.csv')+read('../systems8/extra_joint.csv')
    for z in atomic:
        z['valid']=int(z['DLNR_state']=='valid')
        assert int(z['n'])>0 and z['RT'] in ('1','0') and z['FT'] in ('1','0')
        for m in ext:
            status=z[m+'_state'];old=int(z[m+'_old']);new=int(z[m+'_new'])
            assert status in ['valid','recovered','ambiguous','unresolved']
            assert 0<=old<=new<=1
            if status=='valid':assert old==new
            else:
                assert old==0 and (status=='recovered' or new==0)
                checks[z['task'],z['budget'],m,status,new]+=int(z['n'])
        panels[z['task'],z['budget']].append(z)
    assert checks==public
    assert set(panels)==set(groups)
    assert project(atomic,['RT','SCA_old','InCA_old','DLNR_old','valid'])==project(x,['RT',*ext,'valid'])
    assert project(atomic,['RT','FT','DLNR_old','valid'])==project(y,['RT','FT','DLNR','valid'])
    prior={(r['task'],r['budget']):r for r in read('../systems8/sensitivity.csv')}
    scores={};pairs=[];check=[];mix=[]
    R=np.random.default_rng(4801)
    for t,b in groups:
        g=panels[t,b]
        def count(f):return sum(int(z['n'])*int(f(z)) for z in g)
        n=count(lambda z:1)
        rt=count(lambda z:z['RT']);scores[t,b,'RT']=(n,rt)
        for m in ext:
            good=count(lambda z:z[m+'_new'])
            scores[t,b,m]=(n,good)
            native=count(lambda z:z[m+'_old'])
            def freq(v):return count(lambda z:z[m+'_state']==v)
            rec=freq('recovered')
            inv=n-freq('valid')
            assert inv==rec+freq('ambiguous')+freq('unresolved') and 0<=good-native<=rec
            check.append(dict(task=cats[t],budget=b,method=m,n=n,original_hits=native,invalid=inv,
                unique=rec,ambiguous=freq('ambiguous'),unmatched=freq('unresolved'),recovered_correct=good-native,
                recovered_wrong=rec-good+native,corrected_hits=good,native_pct=num(100*native/n,6),corrected_pct=num(100*good/n,6)))
            strata=defaultdict(lambda:[0,0,0])
            for z in g:strata[int(z['stratum'])][1+int(z['RT'])-int(z[m+'_new'])]+=int(z['n'])
            loss,_,fix=map(int,np.sum(list(strata.values()),axis=0))
            assert fix-loss==rt-good
            trials=np.zeros(10000)
            for j in sorted(strata):
                a=np.array(strata[j])
                trials+=R.multinomial(int(a.sum()),a/a.sum(),len(trials))@[-1,0,1]
            lo,hi=np.percentile(100*trials/n,[2.5,97.5])
            pairs.append(dict(task=cats[t],budget=b,vs=m,n=n,rt=rt,other=good,fixes=fix,losses=loss,
                         pp=num(100*(rt-good)/n,8),lo=num(lo,8),hi=num(hi,8)))
        for version in ('old','new'):
            missing=lambda z:z['DLNR_state'] not in (['valid'] if version=='old' else ['valid','recovered'])
            for rescue in ('FT','RT'):
                def score(z):return int(z[rescue]) if missing(z) else int(z['DLNR_'+version])
                total=count(score)
                fixes=count(lambda z:int(z['RT'])>score(z));losses=count(lambda z:int(z['RT'])<score(z))
                assert fixes-losses==rt-total
                if version=='old' and rescue=='FT':
                    ref=prior[cats[t],b]
                    assert (total,fixes,losses)==tuple(int(ref[k]) for k in ('with_ft','rt_fixes','rt_losses'))
                mix.append(dict(task=cats[t],budget=b,parser=version,backup=rescue,n=n,
                    eligible=count(missing),added=count(lambda z:missing(z) and int(z[rescue])),hits=total,
                    acc=num(100*total/n,7),rt_fixes=fixes,rt_losses=losses,rt_minus_mix=num(100*(rt-total)/n,7)))
    assert all(sum(scores[t,b,'RT'][0] for t in cats)==25263 for b in settings)
    emit('parser_audit.csv',check,write);emit('systems.csv',pairs,write);emit('fallback.csv',mix,write)
    for b in settings:
        print(b,'invalid, unique, ambiguous, correct additions')
        for m in ext:
            print(m,[sum(u[k] for u in check if u['method']==m and u['budget']==b) for k in ('invalid','unique','ambiguous','recovered_correct')])
        leads=[];best=[];positive=0
        for t in cats:
            z=max(ext,key=lambda m:scores[t,b,m][1]);n,h=scores[t,b,z]
            leads.append((scores[t,b,'RT'][1]-h)*100/n)
            best.append(100*h/n)
            positive+=int(float(next(p['lo'] for p in pairs if p['task']==cats[t] and p['budget']==b and p['vs']==z))>0)
        print('strict wins, mean margin, mean of best external, positive pointwise intervals',sum(v>0 for v in leads),num(fmean(leads)),num(fmean(best)),positive)
        print('per-catalog margins',list(map(num,leads)))
    return scores,pairs

def call(z):
    return z['task'],z['budget'],z['method'],int(z['row']),int(z['pass'])
def readmap(files):
    out={}
    for f in files:
        for x in read(f):
            k=call(x)
            assert k not in out
            out[k]=x
    return out
def timing(scores,pairs,write):
    base=readmap(['../external/timing.csv','../systems8/extra_timing.csv'])
    flags=readmap(['../external/timing_match.csv','../systems8/extra_timing_match.csv'])
    meta=readmap(['trace_flags.csv'])
    assert len(base)==24576 and set(base)==set(flags)
    assert set(meta)=={k for k in base if k[2]!='RT'}
    for k,a in meta.items():
        assert all(a[v] in ('0','1') for v in ['invalid','native_same','native_vs_revised'])
        assert flags[k]['agrees']==a['native_same']
    raw=read('resolver_ns.csv')
    masked=read('invalid_keys.csv')
    assert len(raw)==len(masked)==4115
    for i,(x,mask) in enumerate(zip(raw,masked),1):
        assert int(x['key_row'])==i and x['method']==mask['method']
    def q95(x):return float(np.percentile(np.median(x,axis=0),95))
    summary=[];per={'RT':0.};worst={'RT':0.}
    for m,total,expected,positions in zip(ext,[327,177,3611],[33,21,526],[11,7,183]):
        times=np.array([[int(x['t%d_ns'%i]) for i in (1,2,3)] for x in raw if x['method']==m])
        assert times.shape==(total,3) and np.min(times)>0
        clean=np.median(times,axis=1)
        per[m]=float(np.percentile(clean,95))/1e6
        worst[m]=np.max(times)/1e6
        bad=[k for k in meta if k[2]==m and int(meta[k]['invalid'])]
        assert len(bad)==expected and len({k[:-1] for k in bad})==positions
        summary.append(dict(method=m,invalid_accuracy=total,measured_resolver_calls=total*3,
            median_us=num(np.median(clean)/1000,3),p95_us=num(per[m]*1000,3),max_call_us=num(worst[m]*1000,3),
            timed_unresolved=expected,timed_affected_positions=positions))
    emit('resolver_cost.csv',summary,write)
    original={(x['catalog'],x['setting'],x['system']):x for x in read('../systems8/table5.csv')}
    geom={(x['task'],x['setting']):float(x['text']) for x in read('../matched8/panels.csv') if x['method']=='CES'}
    pmap={(z['task'],z['budget'],z['vs']):z for z in pairs}
    table=[];audit=[];comp=[]
    for b in settings:
        for t,label in cats.items():
            n,rt=scores[t,b,'RT']
            ix=np.linspace(0,n-1,128,dtype=int)
            elapsed={};stress={}
            for m in methods:
                keys=[(t,b,m,int(i),rep) for rep in range(3) for i in ix]
                assert len(set(keys))==384
                a=np.array([float(base[k]['ms']) for k in keys]).reshape(3,128)
                v=np.array([int(meta[k]['invalid']) if m!='RT' else 0 for k in keys]).reshape(3,128)
                assert np.isfinite(a).all() and np.min(a)>0
                prior=original[label,b,m]
                tm=q95(a)
                assert abs(tm-float(prior['p95_detail']))<1e-6
                changed=sum(1-int(flags[k]['agrees']) for k in keys)
                assert changed==int(prior['changed'])
                # Only a sensitivity calculation. A timed output is not an accuracy answer.
                variants=[q95(a+v*c) for c in (per[m],worst[m],1.)]
                assert all(y>=tm-1e-8 for y in variants)
                elapsed[m]=tm;stress[m]=variants
                assert scores[t,b,m][0]==n
                h=scores[t,b,m][1]
                table.append(dict(setting=b,catalog=label,system=m,n=n,correct=h,
                    acc_pct=num(Decimal(100)*h/n),p95_ms=num(tm,1),p95_detail=num(tm,7)))
                audit.append(dict(setting=b,catalog=label,method=m,retained=384,
                    timed_unresolved=int(v.sum()),timed_vs_stored_native=changed,
                    native_ms=num(tm,7),plus_p95_ms=num(variants[0],7),plus_max_ms=num(variants[1],7),
                    plus_one_ms=num(variants[2],7),delta_max_ms=num(variants[1]-tm,7)))
            best=max(ext,key=lambda q:scores[t,b,q][1])
            fastest=min(ext,key=elapsed.get)
            gain=100*(rt-scores[t,b,best][1])/n
            g=pmap[label,b,best]
            ranks=lambda x:tuple(sorted(x,key=x.get))
            stable=all(ranks(elapsed)==ranks({m:stress[m][i] for m in methods}) for i in range(3))
            comp.append(dict(setting=b,catalog=label,best_accuracy=best,pp=num(gain,8),lo=g['lo'],hi=g['hi'],
                fastest=fastest,reduction_pct=num(100*(1-elapsed['RT']/elapsed[fastest]),8),
                win_acc=int(gain>0),win_time=int(elapsed['RT']<elapsed[fastest]),win_joint=int(gain>0 and elapsed['RT']<elapsed[fastest]),
                rank_stable=int(stable),win_other_session=int(geom[t,b]<elapsed[fastest])))
    for f,data in [('table5.csv',table),('timing_audit.csv',audit),('contrasts.csv',comp)]:emit(f,data,write)
    for b in settings:
        g=[z for z in comp if z['setting']==b]
        print(b,'accuracy, P95, joint wins, alternate P95 wins, stable ranking',*[sum(z[k] for z in g) for k in ['win_acc','win_time','win_joint','win_other_session','rank_stable']])
        print('median relative P95 reduction',num(median(float(z['reduction_pct']) for z in g),1))
        for m in methods:
            a=[x for x in table if x['system']==m and x['setting']==b]
            print(m,'mean accuracy, mean native P95',num(fmean(100*x['correct']/x['n'] for x in a)),
                  num(fmean(float(x['p95_detail']) for x in a),1))
    print('Max panel P95 increment in the per-method maximum-cost scenario, ms',max(float(x['delta_max_ms']) for x in audit))
    print('PASS corrected Table 5, 64 pairs, 48 accuracy contrasts, 24,576 retained timings, 12,345 resolver timings.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    write='--write' in sys.argv
    timing(*classify(write),write)
