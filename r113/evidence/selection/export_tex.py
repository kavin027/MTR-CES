import csv,sys
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
X=Path(__file__).resolve().parent
M=Path(sys.argv[1])
M.mkdir(parents=True,exist_ok=True)
def read(p):
    with (X/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def val(n,p=2):
    return str(Decimal(str(n)).quantize(Decimal(10)**-p,rounding=ROUND_HALF_UP))
def cell(s,bold):return (r'\textbf{'+s+'}') if bold else s
def row(data):return ' & '.join(data)+r'\\'
def write(name,lines):
    (M/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
def delta(n):
    return ('+' if float(val(n))>0 else '')+val(n)
def interval(a,k,lo='lo',hi='hi',sign=True):
    f=delta if sign else val
    return '$'+f(a[k])+r'\,['+val(a[lo])+','+val(a[hi])+']$'
d={(r['task'],r['setting']):r for r in read('table6.csv')}
short={'BANKING77':'BANK','HWU64':'HWU','SNIPS':'SNIPS','QIC':'QIC','Curekart':'Cure','SOFMattress':'SOF','MICCS':'MICCS','ACID':'ACID','Mean':'Average'}
L=[]
for t in short:
    if t=='Mean': L.append(r'\midrule')
    data=[short[t]]
    for b in ('full','cap10'):
        a=d[t,b]
        for f in ('acc','mr'):
            v=[val(a[k+'_'+f]) for k in ['Near3','FT','CES']]
            data.extend(cell(u,float(u)==max(map(float,v))) for u in v)
    L.append(row(data))
write('selected.tex',L)
L=[]
for a in read('table8.csv'):
    v=[val(a[k]) for k in 'NT ST FT RT'.split()]
    e=[val(a[k]) for k in ('FE','RE')]
    data=[a['K'].capitalize()]+[cell(u,float(u)==max(map(float,e))) for u in e]
    data.extend(cell(u,float(u)==max(map(float,v))) for u in v)
    L.append(row(data+[interval(a,'RT_minus_FT')]))
write('poolrows.tex',L)
if not (X/'table7.csv').exists():sys.exit()
d={(r['method'],r['setting']):r for r in read('table7.csv')}
L=[]
for name,label,scope in [('NT','Near3',r'Anchor $a$'),('FT','$FT$',''),('RT','MTR-CES',''),('pair-FT','$FT$',r'Pair $(a,b)$'),('pair-RT','MTR-CES','')]:
    if name=='pair-FT':L.append(r'\midrule')
    data=[scope,label]
    for b in ('full','cap10'):
        a=d[name,b]
        group=('pair-FT','pair-RT') if name.startswith('pair-') else ('NT','FT','RT')
        top=max(float(d[h,b]['reassigned']) for h in group)
        after=val(a['reassigned'])
        data.extend([val(a['changed'],1),cell(after,after==val(top)),interval(a,'drop','p025','p975',False)])
    L.append(row(data))
write('matchrows.tex',L)

