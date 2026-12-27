"""Render the numerical rows of Table 11 from the paired replay."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
import csv,sys
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
def read(n):
    with (root/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def num(value):
    # Stabilize arithmetic noise below 1e-10 pp before rounding decimal ties.
    a=Decimal(str(round(float(value),10))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
    return '0.00' if a==0 else str(a)
def cell(row,f,lo=None,hi=None,avg=False):
    main=num(row[f])
    if avg:main=r'\mathbf{'+main+'}'
    span=r'\;['+num(row[lo])+',{'+num(row[hi])+'}]' if lo else ''
    return '$'+main+span+'$'
cats=dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
              'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split()))
data={(r['dataset'],r['setting'],r['step']):r for r in read('table11.csv')}
assert len(data)==36
rows=[]
for j,(step,label) in enumerate([('EH',r'(a) Adding the sequential segment to the edges ($E\to H$)'),('HT',r'(b) Allowing all three weights to vary jointly ($H\to T$)')]):
    if j:rows.append(r'\midrule')
    rows.append(r'\multicolumn{5}{@{}l}{\emph{'+label+r'}}\\')
    for key,name in cats.items():
        avg=key=='Average'
        if avg:rows.append(r'\cmidrule{1-5}')
        cells=[name if not avg else r'\textbf{Average}']
        for b in ('full','cap10'):
            r=data[key,b,step]
            cells.extend(cell(r,k,k+'_lo',k+'_hi',avg) for k in ('RN','RF'))
        rows.append(' & '.join(cells)+r'\\')
(out/'pathrows.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')

