"""Recompute Tables 16 and 17 and the earlier enumeration measurements. Default mode is read-only. Requires NumPy."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import csv,gzip,json,sys
import numpy as np

if not __debug__: raise SystemExit("Run with assertions enabled.")
root=Path(__file__).resolve().parent
build='--build' in sys.argv
tasks='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS'.split()
settings=['full','cap10']
panels=list(product(tasks,settings))
methods=['Near3','FW3','FT','CES','FW4']
modes=['cached','raw']
def load(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def report(name,rows):
    if build:
        with (root/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    reference=load(name)
    assert len(rows)==len(reference)
    for x,y in zip(rows,reference):
        assert set(x)==set(y)
        for k,v in x.items():
            if isinstance(v,str):assert y[k]==v
            else: assert abs(float(y[k])-float(v))<1e-8,(name,k,v,y[k])
def key(r):return r['task'],r['setting']
def interval(z):return np.percentile(z,[2.5,97.5])
def quality():
    data=defaultdict(lambda:defaultdict(list))
    for r in load('paired'):
        assert int(r['n'])>0 and all(r[x] in ('0','1') for x in methods)
        data[key(r)][int(r['stratum'])].append([int(r[x]) for x in ['n']+methods])
    assert set(data)==set(panels)
    results=[];paired=[];rng=np.random.default_rng(20261224)
    for t,b in panels:
        sets=[np.asarray(v) for v in data[t,b].values()]
        n=np.array([a[:,0].sum() for a in sets])
        hits=np.array([a[:,0]@a[:,1:] for a in sets])
        for j,m in enumerate(methods):
            results.append(dict(task=t,setting=b,method=m,n=n.sum(),correct=hits[:,j].sum(),
                         acc=100*hits[:,j].sum()/n.sum(),mr=100*(hits[:,j]/n).mean()))
    report('accuracy',results)
    with (root.parent/'interpolation'/'table13.csv').open(encoding='utf8',newline='') as f:
        prior={(r['panel'],r['setting'],r['pair']):r for r in csv.DictReader(f)}
    with (root.parent/'interaction'/'table10.csv').open(encoding='utf8',newline='') as f:
        canonical={(r['dataset'],r['setting'],r['pair']):r for r in csv.DictReader(f)}
    with (root.parent/'interaction'/'counts.csv').open(encoding='utf8',newline='') as f:
        raw_counts={(r['dataset'],r['setting'],r['pair']):r for r in csv.DictReader(f)}
    for t,b in panels+[('Six',b) for b in settings]:
        cats=tasks[:6] if t=='Six' else [t]
        for m in ['Near3','FW3','FT','FW4']:
            reps=10000
            N=fix=loss=0
            samples=np.zeros(reps)
            mr=np.zeros(reps)
            dmr=0.
            for cat in cats:
                st=data[cat,b]
                for rows in st.values():
                    a=np.array(rows)
                    cnt=a[:,0]
                    delta=a[:,1+methods.index('CES')]-a[:,1+methods.index(m)]
                    f=int(cnt[delta==1].sum());l=int(cnt[delta==-1].sum());n=int(cnt.sum())
                    N+=n;fix+=f;loss+=l
                    wt=100./(n*len(st)*len(cats))
                    dmr+=(f-l)*wt
                    if f+l:
                        x=rng.multinomial(n,np.array([f,l,n-f-l])/n,size=reps)
                        change=x[:,0]-x[:,1]
                        samples+=change
                        mr+=change*wt
            lo,hi=interval(samples*100/N);ml,mh=interval(mr)
            source='paired'
            if t!='Six' and m in ('Near3','FT'):
                k=(t,b,'RN' if m=='Near3' else 'RF')
                assert (N,fix,loss)==tuple(int(raw_counts[k][j]) for j in ('n','joint_fixes','joint_losses'))
                lo,hi=float(canonical[k]['final_lo']),float(canonical[k]['final_hi'])
                source='Table10'
            elif t=='Six' and m in ('Near3','FT'):
                z=prior[t,b,'RN' if m=='Near3' else 'RF']
                assert (N,fix,loss)==tuple(int(z[j]) for j in ('n','fix','loss'))
                lo,hi=float(z['lo']),float(z['hi'])
                source='Table13'
            paired.append(dict(task=t,setting=b,vs=m,n=N,fix=fix,loss=loss,pp=(fix-loss)*100/N,lo=lo,hi=hi,mr=dmr,mr_lo=ml,mr_hi=mh,accuracy_ci=source))
    report('differences',paired)
    return {(r['task'],r['setting'],r['method']):r for r in results}
def relax():
    rows=[]
    for t,b in product(('Six','MICCS'),settings):
        parts=[r for r in load('search_patterns') if (r['task']=='MICCS')==(t=='MICCS') and r['setting']==b]
        def count(p):return sum(int(r['n']) for r in parts if p(r))
        fs,=[r for r in load('four') if r['panel']==t and r['budget']==b]
        n=count(lambda r:True)
        hits={k:count(lambda r:r[k]=='1') for k in ('CES','C','A','Exact','H4')}
        assert (n,hits['CES'],hits['H4'])==tuple(int(fs[k]) for k in ['n','RT','H4'])
        def up(k,j):return count(lambda r:r[k]=='1' and r[j]=='0')
        rows.append(dict(panel=t,setting=b,n=n,**hits,B4=int(fs['B4']),Line4=int(fs['Line4']),
                Exact_fix=up('Exact','CES'),Exact_loss=up('CES','Exact'),H4_fix=up('H4','Exact'),H4_loss=up('Exact','H4')))
    report('table24',rows)

def macro_table():
    by=defaultdict(list)
    for r in load('registration_scores'):
        by[key(r)].append(r)
    assert set(by)==set(panels)
    four=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
    for r in load('four_patterns'):
        v=four[r['task'],r['budget']][r['stratum']]
        n=int(r['n'])
        v['n']+=n
        for k in ('T3','B4','Line4','H4'):
            v[k]+=int(r[k])*n
        v['B4_fix']+=n*(r['B4']=='1' and r['T3']=='0')
        v['B4_loss']+=n*(r['B4']=='0' and r['T3']=='1')
        v['H4_fix']+=n*(r['B4']=='0' and r['H4']=='1')
        v['H4_loss']+=n*(r['B4']=='1' and r['H4']=='0')
    tables=[]
    for a in load('table24'):
        t,b=a['panel'],a['setting']
        cats=tasks[:6] if t=='Six' else [t]
        row={'panel':t,'setting':b}
        for k in ('CES','C','A','Exact','B4','Line4','H4'):
            mr=[];total=0
            for c in cats:
                f=list(four[c,b].values())
                u=f if k in ('B4','Line4') else by[c,b]
                assert len(f)==len(by[c,b])
                for j,h in [('CES','T3'),('H4','H4')]:
                    assert sorted((int(r['n']),int(r[j])) for r in by[c,b])==sorted((r['n'],r[h]) for r in f)
                mr.append(100*np.mean([int(r[k])/int(r['n']) for r in u]))
                total+=sum(int(r[k]) for r in u)
            assert total==int(a[k])
            row[k]=np.mean(mr)
        for k in ('B4_fix','B4_loss','H4_fix','H4_loss'):
            row[k]=sum(r[k] for c in cats for r in four[c,b].values())
        tables.append(row)
    report('table24_recall',tables)

def historical(scores):
    a=defaultdict(lambda:defaultdict(dict))
    for r in load('historical_times'):
        a[r['task'],r['method'],r['mode']][r['row']][r['rep']]=int(r['ns'])
    old=load('historical')
    p={}
    for r in old:
        k=r['catalog'],r['method'],r['mode']
        assert len(a[k])==128 and all(len(v)==3 for v in a[k].values())
        y=np.array([np.median(list(u.values())) for u in a[k].values()])
        p[k]=np.percentile(y,95)/1e6
        assert abs(p[k]-float(r['request_median_p95_ms']))<1.e-8
    assert len(p)==16
    rows=[]
    for t,m in product(['BANKING77','QIC'],['Nearest3','R1','R1-no-table','Exact']):
        d=[r for r in load('historical_exact') if r['task']==t]
        n=sum(int(x['n']) for x in d)
        if m=='Exact':
            acc=sum(int(x['correct']) for x in d)*100/n
            mr=100*np.mean([int(x['correct'])/int(x['n']) for x in d])
        else:
            ref=scores[t,'full','Near3' if m=='Nearest3' else 'CES']
            assert n==ref['n']
            acc,mr=ref['acc'],ref['mr']
        index,={float(r['index_MiB']) for r in old if r['catalog']==t and r['method']==m}
        rows.append(dict(task=t,method=m,n=n,acc=acc,mr=mr,search=p[t,m,'cached'],text=p[t,m,'raw'],index=index))
    report('table25',rows)
def timing(scores):
    times=defaultdict(lambda:np.zeros((128,3,5,2),dtype=np.int64))
    errors=defaultdict(int)
    info=json.loads((root/'environment.json').read_text())
    with gzip.open(root/'timing.csv.gz','rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            k=key(r)
            rank,rep,slot,ns,check=map(int,(r[z] for z in ['rank','rep','slot','ns','match']))
            j,h=methods.index(r['method']),modes.index(r['mode'])
            assert 0<=rank<128 and rep in range(3) and slot in range(5)
            assert j==((127-rank if rep==1 else rank)+rep+slot)%5
            assert ns>0 and check in (0,1) and (h==1 or check)
            assert not times[k][rank,rep,j,h]
            times[k][rank,rep,j,h]=ns
            errors[k,j,h]+=1-check
    if not (build and '--partial' in sys.argv):
        assert set(times)==set(panels) and len(info)==14
    rows=[];pairs=[];passes=[]
    for t,b in panels:
        k=(t,b)
        if k not in times:continue
        assert np.all(times[k]>0) and info[t+'-'+b]['threads']==1
        obs=times[k]/1e6
        y=np.median(obs,axis=1)
        p=np.percentile(y,95,axis=0)
        ix=np.random.default_rng(2117).integers(0,128,size=(5000,128))
        for j,m in enumerate(methods):
            rows.append(dict(**scores[t,b,m],search=p[j,0],text=p[j,1],unmatched=errors[k,j,1]))
            for rep in range(3):
                v=np.percentile(obs[:,rep,j,:],95,axis=0)
                passes.append(dict(task=t,setting=b,method=m,rep=rep,search=v[0],text=v[1]))
        for h,mode in enumerate(modes):
            draws=np.column_stack([np.percentile(y[:,j,h][ix],95,axis=1) for j in range(5)])
            for j,m in enumerate(methods):
                if j==3:continue
                lo,hi=interval(draws[:,3]-draws[:,j])
                pairs.append(dict(task=t,setting=b,vs=m,mode=mode,ms=p[3,h]-p[j,h],lo=lo,hi=hi))
    report('table26',rows)
    report('paired_times',pairs)
    report('pass_p95',passes)
    print('PASS',len(times),'matched timing panels,',3840*len(times),'measurements. Fresh text decisions differing from archived vector decisions:',sum(errors.values()))
if __name__=='__main__':
    scores=quality()
    relax()
    macro_table()
    historical(scores)
    timing(scores)
    print('PASS Tables 16 and 17, historical enumeration measurements and paired differences.')
