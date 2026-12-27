"""Emit manuscript fragments from the archived evidence. Example: python -B export_tex.py OUTPUT_DIR"""
from replay import *
from decimal import Decimal,ROUND_HALF_UP
def f(x,k=2):
    q=Decimal(str(round(float(x),10))).quantize(Decimal(1).scaleb(-k),rounding=ROUND_HALF_UP)
    return str(q) if q else str(abs(q))
def top(x,z,k=2):
    return r'\textbf{'+f(x,k)+'}' if f(x,k)==f(z,k) else f(x,k)
def line(row):return ' & '.join(map(str,row))+r'\\'
def out(name,rows):(base/(name+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf8',newline='\n')
def bar(s,n=8):
    return ([] if s=='full' else [r'\midrule'])+[r'\multicolumn{'+str(n)+r'}{@{}l}{\emph{'+('Full registration' if s=='full' else 'Cap-10 registration')+r'}}\\']
base=Path(sys.argv[1]);base.mkdir(exist_ok=True,parents=True)
raw=read('../external/table5.csv')
tim=read('../efficiency/table26.csv')
fw={(r['dataset'],r['setting'],r['method']):r for r in read('comparison.csv')}
external=[];wider=[];speed=[];rows=[];bounds=[]
tri={keys(r):r for r in read('../wider/metrics.csv')}
four={keys(r):r for r in read('../fourth/table16.csv')}
geom={keys(r):r for r in read('certificates.csv')}
ns={keys(r):r for r in read('decisions.csv')}
ss=['RT','SCA','InCA','DLNR']
for s in SET:
    external+=bar(s,9);wider+=bar(s,8);bounds+=bar(s,8);rows+=bar(s,6)
    by={(d['catalog'],d['system']):(100*int(d['correct'])/int(d['n']),float(d['p95_detail'])) for d in raw if d['setting']==s}
    for t in DS[:6]+['Average']:
        tag=SHORT[t]
        vals=[by[tag,m] if t!='Average' else [mean(by[SHORT[ds],m][i] for ds in DS[:6]) for i in (0,1)] for m in ss]
        if t=='Average':external.append(r'\cmidrule{1-9}')
        external.append(line([tag if t!='Average' else r'Matched mean']+[top(x,fn([z[i] for z in vals]),2-i) for pair in vals for i,(x,fn) in enumerate(zip(pair,(max,min)))]))
    external.append(r'\cmidrule{1-9}')
    for t in DS[6:]:
        acc=float(fw[t,s,'CES']['acc'])
        if t=='MICCS':lat=next(float(x['text']) for x in tim if x['method']=='CES' and x['setting']==s and x['task']==t)
        else:
            times=defaultdict(list)
            for r in read('ac_time.csv'):
                if r['setting']==s:times[r['row']].append(int(r['ns'])/1e6)
            lat=np.percentile([np.median(v) for v in times.values()],95)
        external.append(line([t,f(acc),f(lat,1),r'\multicolumn{6}{c}{External comparisons incomplete}']))
    for t in DS+['Average']:
        tx='Mean' if t=='Average' else t
        tag=SHORT[t]
        g=geom[t,s]
        if t=='Average':
            wider.append(r'\cmidrule{1-8}');bounds.append(r'\cmidrule{1-8}');rows.append(r'\cmidrule{1-6}')
        a=tri[tx,s];b=four[t,s]
        # Bold within the nested search comparison and the four-example comparison separately.
        row=[tag]
        for group in (['CES','C','A','Exact'],['B4','Line4','H4']):
            scores=[[float(a[k+'_'+m] if k in ('CES','C','A','Exact') else b[m+'_'+k]) for m in ('acc','mr')] for k in group]
            for z in scores:
                row.append(r'\,/\,'.join(top(z[i],max(q[i] for q in scores)) for i in (0,1)))
        wider.append(line(row))
        vals=[[float(fw[t,s,k][m]) for m in ('acc','mr')] for k in M]
        rows.append(line([tag]+[r'\,/\,'.join(top(z[i],max(p[i] for p in vals)) for i in (0,1)) for z in vals]))
        rates=[float(g[v]) for v in ('pool_original','pool_half','pool_sides','label_original','label_half','label_sides','scan')]
        bounds.append(line([tag]+[top(v,max(group)) for group in [rates[:3],rates[3:]] for v in group]))
    for metric in ['search','text']:
        group=[mean(float(r[metric]) for r in tim if r['setting']==s and r['method']==k) for k in M]
        speed.append(line([('Full' if s=='full' else 'Cap-10')+(' search' if metric=='search' else ' end-to-end')]+[top(x,min(group),3 if metric=='search' else 2) for x in group]))
bridge=[]
for t in DS+['Average']:
    if t=='Average':bridge.append(r'\midrule')
    values=[]
    for s in SET:
        g=geom[t,s]
        values.extend(f(g[v]) for v in ('any','rivals','winner'))
        values.append(f(g['switch'],3))
    bridge.append(line([SHORT[t]]+values))
out('readouts',external);out('bridge',bridge);out('nested',bounds)
out('wider',wider);out('fwacc',rows);out('fwspeed',speed)
