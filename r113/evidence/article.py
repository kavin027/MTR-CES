"""Produce and verify tables from public data. No inference."""
import sys,math,statistics
from pathlib import Path
import numpy as np
from compact import load,exch,completion,timed,row,mark,mean,reg
names='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
short=dict(zip(names,'BANK HWU SNIPS QIC Cure SOF MICCS ACID'.split()))
def cells(a,places=2,reverse=False):
    best=(min if reverse else max)(a)
    from decimal import Decimal, ROUND_HALF_UP
    def display(v):return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP))
    return [mark(display(t)) if display(t)==display(best) else display(t) for t in a]
def sysrows():
    t=load('parser105/table5.csv')
    assert len(t)==64
    for s,lab in zip(reg,['Full','Cap-10']):
        if s=='cap10':yield r'\midrule'
        yield r'\multicolumn{9}{@{}l}{\emph{'+lab+r' registration}}\\'
        A=[];L=[]
        for d in names:
            u=[next(x for x in t if x['catalog']==short[d] and x['setting']==s and x['system']==m) for m in ('RT','SCA','InCA','DLNR')]
            a=[100*int(x['correct'])/int(x['n']) for x in u]
            l=[float(x['p95_detail']) for x in u]
            assert len({x['n'] for x in u})==1 and min(l)>0
            A.append(a);L.append(l)
            yield row([short[d]]+[w for j,x in enumerate(u) for w in ((mark if a[j]==max(a) else str)(x['acc_pct']),(mark if l[j]==min(l) else str)(x['p95_ms']))])
        A=np.array(A);L=np.array(L)
        print(s,'vs strongest, median latency reduction, accuracy leads, timing leads:',(A[:,0]-A[:,1:].max(1)).mean(),100*np.median(1-L[:,0]/L[:,1:].min(1)),sum(A[:,0]>A[:,1:].max(1)),sum(L[:,0]<L[:,1:].min(1)))
        yield r'\cmidrule{1-9}'
        yield row(['Mean']+[w for duo in zip(cells(A.mean(0)),cells(L.mean(0),1,True)) for w in duo])
def select():
    P={(q['catalog'],q['setting'],q['method']):q for q in load('decision/performance.csv')}
    C={(q['catalog'],q['setting']):q for q in load('controls109/mean_summary.csv')}
    for d in names:
        z=[short[d]]
        for s in reg:
            assert abs(float(C[d,s]['acc_RT'])-float(P[d,s,'R']['acc']))<1e-8
            z+=cells([float(C[d,s]['acc_mean'])]+[float(P[d,s,k]['acc']) for k in ('N','I','FT','R')])
        yield row(z)

def paired():
    P={(q['setting'],q['method']):q for q in load('decision/pairs.csv') if q['catalog']=='Mean8'}
    w={(q['setting'],q['vs']):q for q in load('robust106/weighting.csv')}
    F={q['setting']:q for q in load('robust106/fits.csv') if q['selector']=='R'}
    for k,lab in zip(['N','I','FT','E'],['Near3','Independent','$FT$','CES edges']):
        line=[lab]
        for s in reg:
            if k=='E':
                a=F[s];fields=['ET_fix','ET_loss','ET_pp','ET_lo','ET_hi']
            else:
                a=P[s,k];fields=['all_fix','all_harm','all_pp','acc_lo','acc_hi']
                b=w[s,k+'T' if k!='FT' else k]
                assert abs(float(a['all_pp'])-float(b['equal_pp']))<1.e-8
                assert [int(a[l]) for l in fields[:2]]==[int(b[l]) for l in ('fixes','losses')]
            i,j,pp,lo,hi=[a[l] for l in fields]
            line.extend([i,j,'$%+.2f\\, [%.2f,%.2f]$'%(float(pp),float(lo),float(hi))])
        yield row(line)
def pool():
    ts=[load('selection/table8.csv'),load('cappool/table8.csv')]
    assert len(ts[0])==5 and len(ts[1])==4
    for k in ['3','4','6','10','all']:
        r=[k if k!='all' else 'All']
        for s,ds in enumerate(ts):
            z=next(t for t in ds if t['K']==('10' if s==1 and k=='all' else k))
            r+=cells([float(z[a]) for a in ['NT','ST','FT','RT']])
            r.append('%.2f'%float(z['MR_RT']))
        yield row(r)
def supports():
    t=load('fourth/table16.csv')
    ds=['MTR-CES','B4','Line4','H4']
    for s,lab in zip(reg,['Full','Cap-10']):
        r=[lab]
        for m in ['acc','mr']:
            r+=cells([mean(t,m+'_'+d,s) for d in ds])
        yield row(r)
def gains():
    t=load('paths/gains.csv')
    for k,label in zip(['N','F','R','RN','RF'],['Nearest','Frank--Wolfe','CES',r'$\mathcal I(R,N)$',r'$\mathcal I(R,F)$']):
        if k=='RN':yield r'\midrule'
        r=[label]
        for s in reg:
            for m in ['acc','mr']:
                u={a['method']:a for a in t if a['dataset']=='Average' and a['setting']==s and a['metric']==m}
                v=u[k]
                if len(k)==2:assert abs(float(u['R']['pp'])-float(u[k[-1]]['pp'])-float(v['pp']))<1e-9
                z='%.2f'%float(v['pp'])
                if len(k)==1 and float(v['pp'])==max(float(u[j]['pp']) for j in 'NFR'):z=r'\mathbf{'+z+'}'
                r+=['$'+z+r'\, [%.2f,%.2f]$'%(float(v['lo']),float(v['hi']))]
        yield row(r)
def openings():
    z=load('competition/paired_opening.csv')
    ctr=load('fits/counts.csv');fx=load('fits/table9.csv')
    collected={s:[] for s in reg}
    for d in names:
        r=[short[d]]
        for s in reg:
            q=[t for t in z if t['dataset']==d and t['setting']==s]
            w=lambda cat:np.array([int(t[cat]) for t in q])
            a,b,c,e,n=map(w,['edge','reference_only','rivals_only','filled','count'])
            assert ((a<=b)&(c<=a)&(c<=e)&(e<=b)).all()
            counts=[int(n@h) for h in (b>a,e>a,c<a,e<a)]
            u,f,x,l=counts
            v=next(t for t in ctr if (t['dataset'],t['setting'],t['selector'],t['step'])==(d,s,'R','ET'))
            assert [f,l,int(n.sum())]==[int(v[k]) for k in ('fixes','losses','n')]
            val=next(t for t in fx if (t['dataset'],t['setting'],t['selector'])==(d,s,'R'))
            ac,mr=[float(val[k+'_gain']) for k in ('acc','mr')]
            assert math.isclose(100*(f-l)/n.sum(),ac,abs_tol=1e-8)
            assert abs(100*(n@a)/n.sum()-float(val['acc_E']))<1e-8
            it=next(float(t['interaction']) for t in load('interaction/table10.csv') if (t['dataset'],t['setting'],t['pair'])==(d,s,'RN'))
            collected[s].append([u,f,x,l,ac,mr,it])
            r+=[f'{f}/{u}',f'{l}/{x}']+['$%+.2f$'%t for t in (ac,mr,it)]
        yield row(r)
    yield r'\midrule'
    totals=['Total'];averages=['Mean']
    for s in reg:
        q=np.array(collected[s])
        u,f,x,l=q[:,:4].sum(0).astype(int)
        totals+=[f'{f}/{u}',f'{l}/{x}',r'\multicolumn{3}{c}{}']
        averages+=[r'\multicolumn{2}{c}{}']+['$%+.2f$'%t for t in q[:,4:].mean(0)]
    yield row(totals);yield row(averages)
def nested():
    import collections
    xs=load('competition/nested_counts.csv')
    means={}
    for s in reg:
        for key in ('point','segment','edge','face'):
            acc=[];mr=[]
            for d in names:
                q=[x for x in xs if (x['setting'],x['dataset'])==(s,d)]
                nt=collections.Counter();nc=collections.Counter()
                for x in q:
                    nt[x['stratum']]+=int(x['count'])
                    nc[x['stratum']]+=int(x['count'])*int(x[key])
                acc.append(100*sum(nc.values())/sum(nt.values()))
                mr.append(statistics.fmean([100*nc[c]/nt[c] for c in nt]))
                if key in ('edge','face'):
                    fx=next(t for t in load('fits/table9.csv') if (t['setting'],t['dataset'],t['selector'])==(s,d,'R'))
                    k='E' if key=='edge' else 'T'
                    assert math.isclose(acc[-1],float(fx['acc_'+k]),abs_tol=1e-9)
                    assert math.isclose(mr[-1],float(fx['mr_'+k]),abs_tol=1e-9)
            means[s,key]=[statistics.fmean(v) for v in [acc,mr]]
    for s in reg:
        fit=next(a for a in load('robust106/fits.csv') if a['selector']=='R' and a['setting']==s)
        for key in 'SHTE':
            v=[float(fit[t+'_'+key]) for t in ('acc','mr')]
            if key in 'ET':assert np.allclose(v,means[s,'edge' if key=='E' else 'face'],rtol=0,atol=1.e-9)
            means[s,key]=v
    keys=['point','segment','E','S','H','T']
    lines=list(zip(*(cells([means[s,k][j] for k in keys]) for s in reg for j in (0,1))))
    for label,values in zip(['Nearest point','First segment','Best edge ($E$)','Sequential ($S$)','Better of $E$ and $S$ ($H$)','Filled triangle ($T$)'],lines):
        yield row([label,*values])

def decisions():
    cert={(q['catalog'],q['setting']):q for q in load('decision/certificate.csv')}
    scan={(q['dataset'],q['setting']):q for q in load('coverage/decisions.csv')}
    for d in names+['Mean8']:
        if d=='Mean8': yield r'\midrule'
        line=[short.get(d,'Total')]
        for s in reg:
            a=cert[d,s]
            other=[scan[d,s]] if d!='Mean8' else [scan[n,s] for n in names]
            assert sum(int(v['n']) for v in other)==int(a['n'])
            line.extend([f"{sum(int(v['switch']) for v in other):,}",f"{sum(int(v['scan']) for v in other):,}"])
            src='support107/'+('pooled.csv' if d=='Mean8' else 'by_catalog.csv')
            t,=[v for v in load(src) if v['catalog']==('pooled' if d=='Mean8' else d) and v['stratum']=='all' and v['setting']==s]
            assert int(a['active'])==int(t['n']) and int(a['novel'])==int(t['gamma'])
            assert int(t['extra'])==int(t['support'])-int(t['gamma'])
            line.extend([f"{int(t[k]):,}" for k in ('n','gamma','support')])
        yield row(line)
def three():
    P={(q['setting'],q['method']):q for q in load('decision/performance.csv') if q['catalog']=='Mean8'}
    A={(q['setting'],q['method']):q for q in load('mechanisms/precision.csv') if q['catalog']=='Mean8'}
    Q={(q['setting'],q['method']):q for q in load('decision/pairs.csv') if q['catalog']=='Mean8'}
    methods=['R','I','N','FT']
    values={}
    for s in reg:
        z=[[*map(float,[A[s,k]['k3'],P[s,k]['consistency'],P[s,k]['acc'],P[s,k]['mr']])] for k in methods]
        values[s]=list(zip(*(cells(v) for v in zip(*z))))
    for j,label in enumerate(['MTR-CES','Independent', 'Near3', '$FT$']):
        line=[label]
        for s in reg:line.extend(values[s][j])
        yield row(line)
def stratified():
    products={(x["setting"],x["outside"]):int(x["product_pass"]) for x in load("scale111/scale.csv") if x["catalog"]=="POOL"}
    old={(x['setting'],x['stratum']):x for x in load('support107/pooled.csv')}
    data={(x['setting'],x['stratum']):x for x in load('support108/pooled.csv')}
    for s,lab in zip(reg,['Full','Cap-10']):
        if s=='cap10':yield r'\midrule'
        for k,d in [('keep','Kept'),('omit','Omitted'),('all','All')]:
            t=data[s,k];v=old[s,k]
            assert all(t[a]==v[b] for a,b in [('n','n'),('support','support'),('gamma','gamma'),('seq','sequential')])
            assert int(t['support'])<=int(t['seq'])<=int(v['joint'])
            product=products[s,dict(keep='1',omit='2',all='all')[k]]
            line=[lab,d,f"{int(t['n']):,}",f"{product:,}",f"{float(t['uniform']):,.1f}"]
            line.extend(f"{int(t[x]):,}" for x in ['anchor','gamma','support','seq'])
            line.extend([f"{int(v['joint']):,}",t['support_only'],t['anchor_only']])
            yield row(line)
def strata111():
    D={(r['setting'],r['group'],r['contrast']):r for r in load('strata111/contributions.csv')}
    for s,lab in zip(reg,['Full','Cap-10']):
        for k in ('11','00','10','01','all'):
            a,b,c=(D[s,k,x] for x in ('IT-FT','RT-IT','RT-FT'))
            assert a['n']==b['n']==c['n']
            assert abs(float(a['pp'])+float(b['pp'])-float(c['pp']))<1e-9
            assert sum(int(b[t]) for t in ('both','neither','IT_only','RT_only'))==int(b['n'])
            yield k, [lab if k=='11' else '']+(['All',''] if k=='all' else [('Yes' if x=='1' else 'No') for x in k]),a,b,c
def attribution():
    for k,key,a,b,c in strata111():
        if key[0]=='Cap-10':yield r'\midrule'
        def est(t):return r'$%+.3f\,[%.3f,%.3f]$'%tuple(float(t[j]) for j in ('pp','lo','hi'))
        yield row(key+[b['n'],est(a),est(b),est(c)])

def sides():
    g={(r['setting'],r['group']):r for r in load('sides112/ft_groups.csv') if r['catalog']=='Mean8'}
    for k,key,a,b,c in strata111():
        if k=='all':continue
        if key[0]=='Cap-10':yield r'\midrule'
        z=g[b['setting'],k]
        assert abs(float(z['net_pp'])-float(c['pp']))<1e-10
        yield row(key+[b[t] for t in ('RT_only','IT_only','both','neither')]+[x[t] for x in (b,c) for t in ('fix','loss')]+['$%+.3f$'%float(z[p+'_pp']) for p in ('annotated','rival')])

def sideeffects():
    d={r['setting']:r for r in load('sides112/contributions.csv') if r['catalog']=='Mean8' and r['contrast']=='RT-FT'}
    for s,lab in zip(reg,['Full','Cap-10']):
        yield row([lab]+[r'$%+.3f\,[%.3f,%.3f]$'%tuple(float(d[s][p+'_'+j]) for j in ('pp','lo','hi')) for p in ('annotated','rival','net')])


def fourpaths():
    data={(x['source'],x['target'],x['setting']):x for x in load('mechanism108/support_comparisons.csv')}
    for i,j in [('MTR-CES','B4'),('B4','H4'),('MTR-CES','Line4'),('Line4','H4')]:
        line=[i+r' $\to$ '+j]
        for s in reg:
            d=data[i,j,s]
            line+=[d['fix']+'/'+d['harm'],r'$%+.3f\,[%.3f,%.3f]$'%tuple(float(d[k]) for k in ('acc_pp','acc_lo','acc_hi'))]
        yield row(line)


def weighting():
    W={(t['setting'],t['vs']):t for t in load('robust106/weighting.csv')}
    for k in ('SCA','InCA','DLNR','BestExternal'):
        line=['Best external' if k=='BestExternal' else k]
        for s in reg:
            v=W[s,k]
            line+=[f"{int(v[t]):,}" for t in ('fixes','losses')]+['$%+.2f$'%float(v[t]) for t in ('equal_pp','pooled_pp')]
        yield row(line)
def pathgains():
    f={(q['setting'],q['selector']):q for q in load('robust106/fits.csv')}
    for s,lab in zip(reg,['Full','Cap-10']):
        if s!='full':yield r'\midrule'
        for k,l in zip('NFR',['Nearest','Frank--Wolfe','CES']):
            t=f[s,k]
            yield row([lab,l]+[r'$%.3f\,[%.2f,%.2f]$'%tuple(float(t[step+'_'+key]) for key in ('pp','lo','hi')) for step in ('EH','HT','ST')])
def reversals():
    import json
    results=json.loads((Path(__file__).resolve().parent/'scope113'/'results.json').read_text(encoding='utf8'))
    for key,label in [('fix','Fix'),('loss','Loss'),('flips','Fix or loss'),('unchanged','Unchanged'),('all','All')]:
        line=[label]
        for s in ('full','cap10'):
            d=results['sides'][s]['FT'][key]
            line += [f"{d['n']:,}"] + [r'$%+.3f$'%d[k] if abs(d[k])>1e-12 else '$0.000$' for k in ('own','rival','net')]
        yield row(line)
def build(target=None,check=False):
    mapping={'fourpaths':fourpaths,'pathgains':pathgains,'weighting':weighting,'readouts':sysrows,'nested':nested,'selected':select,'paired':paired,'poolsize':pool,'supports':supports,'fitgains':gains,'openings':openings,'completion':decisions,'three':three,'stratified':stratified,'reversals':reversals,'sideeffects':sideeffects,'sides':sides,'attribution':attribution,'timed':timed}
    for name,fn in mapping.items():
        a='\n'.join(fn())+'\n'
        if target:
            p=Path(target)/(name+'.tex')
            if check:assert a==p.read_text(encoding='utf8'),p
            else:p.write_text(a,encoding='utf8')
    print('PASS All numerical fragments for article Tables 5-12.')
if __name__=='__main__':
    build(sys.argv[1] if len(sys.argv)>1 else None,'--check' in sys.argv)
