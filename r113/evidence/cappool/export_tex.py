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
    if float(val(n))==0: return '0.00'
    return ('+' if float(val(n))>0 else '')+val(n)
def interval(a,k,lo='lo',hi='hi',sign=True):
    f=delta if sign else val
    return '$'+f(a[k])+r'\,['+val(a[lo])+','+val(a[hi])+']$'
L=[]
for a in read('table8.csv'):
    v=[val(a[k]) for k in 'NT ST FT RT'.split()]
    e=[val(a[k]) for k in ('FE','RE')]
    data=[a['K'].capitalize()]+[cell(u,float(u)==max(map(float,e))) for u in e]
    data.extend(cell(u,float(u)==max(map(float,v))) for u in v)
    L.append(row(data+[interval(a,'RT_minus_FT')]))
write('cappool.tex',L)
