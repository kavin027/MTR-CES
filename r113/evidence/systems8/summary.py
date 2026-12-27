"""Compute Table 5 system-level summaries using counts and unrounded timings."""
import csv
from pathlib import Path
from statistics import fmean,median
from decimal import Decimal, ROUND_HALF_UP

def show(v,places=2):
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP))
def calculate():
    def read(f):
        with (Path(__file__).resolve().parent/f).open(encoding='utf-8-sig',newline='') as fp:
            return list(csv.DictReader(fp))
    main=read('table5.csv')
    arms=['RT','SCA','InCA','DLNR']
    C={(x['budget'],x['task']):x for x in read('contrasts.csv')}
    P={(x['budget'],x['task'],x['vs']):x for x in read('systems.csv')}
    F={(x['budget'],x['task']):x for x in read('sensitivity.csv')}
    assert len(C)==len(F)==16 and len(P)==48
    report={}
    for b in ['full','cap10']:
        data={k:{} for k in ['BANK','HWU','SNIPS','QIC','Cure','SOF','MICCS','ACID']}
        for x in main:
            if x['setting']!=b:continue
            data[x['catalog']][x['system']]=x
        parts={}
        for k,g in data.items():
            assert len(g)==4 and set(g)==set(arms)
            a={m:100*int(g[m]['correct'])/int(g[m]['n']) for m in arms}
            l={m:float(g[m]['p95_detail']) for m in arms}
            ca=max(arms[1:],key=a.get);cl=min(arms[1:],key=l.get)
            dif=a['RT']-a[ca]
            drop=100*(1-l['RT']/l[cl])
            c=C[b,k]
            assert c['most_accurate']==ca and c['fastest']==cl
            assert abs(dif-float(c['pp']))<1e-7 and abs(drop-float(c['reduction_pct']))<1e-5
            assert int(c['faster'])==int(drop>0)
            h=100*int(F[b,k]['with_ft'])/int(F[b,k]['n'])
            parts[k]=dict(accuracy=a,p95=l,opponent=ca,quickest=cl,gain=dif,drop=drop,lead=dif>0,
                faster=drop>0,joint=(dif>0 and drop>0),alternate_flip=int(c['faster'])!=int(c['faster_alt']),
                positive=float(P[b,k,ca]['lo'])>0,hybrid=h,hybrid_lead=(dif>0 and a['RT']>h),
                changed={m:int(g[m]['changed']) for m in arms})
        vals=list(parts.values())
        report[b]=dict(parts=parts,acc={m:fmean(x['accuracy'][m] for x in vals) for m in arms},
          ms={m:fmean(x['p95'][m] for x in vals) for m in arms},
          diff=fmean(x['gain'] for x in vals),saving=median(x['drop'] for x in vals),
          hybrid_mean=fmean(x['hybrid'] for x in vals),
          changed={m:sum(x['changed'][m] for x in vals) for m in arms},
          **{s:sum(x[s] for x in vals) for s in ['lead','faster','joint','positive','hybrid_lead','alternate_flip']})
    return report
if __name__=='__main__':
    q=calculate()
    for b,y in q.items():
        print(b,'leads in accuracy, P95, both:',y['lead'],y['faster'],y['joint'],'of 8')
        print('  mean difference vs best external (pp), median P95 reduction (%):',show(y['diff']),show(y['saving'],1))
        print('  pointwise lower endpoint above zero:',y['positive'],'latency flips in alternate session:',y['alternate_flip'])
        print('  changes in timed predictions:',y['changed'])
        print('  replacing invalid labels with FT, DLNR mean accuracy:',show(y['hybrid_mean']),'MTR-CES accuracy leads:',y['hybrid_lead'])

