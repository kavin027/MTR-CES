"""Produce Table 9 and its expanded companion data. No raw requests are used."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import csv,sys
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
with (Path(__file__).resolve().parent/'table9.csv').open(encoding='utf8',newline='') as f:
    d={(x['dataset'],x['setting'],x['selector']):x for x in csv.DictReader(f)}
assert len(d)==54
def f(v):
    s=Decimal(str(round(float(v),10))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return str(s) if s else '0.00'
labels=dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
                'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split()))
a=[];b=[]
for t,name in labels.items():
    if t=='Average':a.append(r'\midrule')
    elif a:a.append(r'\addlinespace[2.5pt]')
    for x in 'NFR':
        if x=='N':row=[name if t!='Average' else r'\textbf{Average}']
        else:row=['']
        row.append('$'+x+'$')
        for s in ('full','cap10'):
            r=d[t,s,x]
            for m in ('acc','mr'):
                for k in 'ESHT':
                    key=m+'_'+k
                    high=max(float(d[t,s,u][key]) for u in 'NFR')
                    v=f(r[key])
                    row.append(r'\textbf{'+v+'}' if abs(float(r[key])-high)<1e-9 else v)
        a.append(' & '.join(row)+r'\\')
for x,label in [('N','Nearest'),('F',r'Frank--Wolfe'),('R','CES')]:
    row=[label+' ($'+x+'$)']
    for s in ('full','cap10'):
        r=d['Average',s,x]
        for m in ('acc','mr'):
            value,lo,hi=[f(r[m+'_'+k]) for k in ('gain','lo','hi')]
            if float(r[m+'_gain'])==max(float(d['Average',s,i][m+'_gain']) for i in 'NFR'):
                value=r'\mathbf{'+value+'}'
            row.append('$'+value+r'\;['+lo+',{'+hi+'}]$')
    b.append(' & '.join(row)+r'\\')
for name,lines in [('fitscores',a),('fitgains',b)]:
    (out/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')

