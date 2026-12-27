"""Render the numerical rows in Table 10 and the four ACID rows in Table 13."""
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
    span=r'\,['+num(row[lo])+','+num(row[hi])+']' if lo else ''
    return '$'+main+span+'$'
cats=dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
              'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split()))
data={(r['dataset'],r['setting'],r['pair']):r for r in read('table10.csv')}
assert len(data)==36
rows=[]
for j,(pair,label) in enumerate([('RN',r'(a) CES minus nearest selection ($R-N$)'),('RF',r'(b) CES minus Frank--Wolfe selection ($R-F$)')]):
    if j:rows.append(r'\midrule')
    rows.append(r'\multicolumn{7}{@{}l}{\emph{'+label+r'}}\\')
    for key,name in cats.items():
        avg=key=='Average'
        if avg:rows.append(r'\cmidrule{1-7}')
        cells=[name if not avg else r'\textbf{Average}']
        for b in ('full','cap10'):
            r=data[key,b,pair]
            cells.extend([cell(r,'edge',avg=avg),cell(r,'final','final_lo','final_hi',avg),cell(r,'interaction','lo','hi',avg)])
        rows.append(' & '.join(cells)+r'\\')
(out/'interactionrows.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')
f={(r['setting'],r['X']):r for r in read('acid_flows.csv')}
rows=[]
for b,name in [('cap10','Cap-10'),('full','Full')]:
    for x in ('N','F'):
        r=f[b,x]
        row=['ACID, '+name if x=='N' else '', '$'+x+'$',f"{int(r['n11']):,}",r['X_only'],r['R_only']]
        row.extend('$'+r[k]+'$' for k in ('P','Q','U','I_n'))
        row.append(cell(r,'rate','lo','hi'))
        rows.append(' & '.join(row)+r'\\')
(out/'acidrows.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')

