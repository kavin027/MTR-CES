"""Render the numerical rows of Table 12 from the paired replay."""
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
    span=r'\mkern2mu['+num(row[lo])+'{,}{'+num(row[hi])+'}]' if lo else ''
    return '$'+main+span+'$'
cats=dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
              'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split()))
data={(r['dataset'],r['setting']):r for r in read('table12.csv')}
assert len(data)==18
for panel,count,fn in [('accuracy',13,'tieacc'),('contrasts',7,'tiecontrasts')]:
    rows=[]
    for key,name in cats.items():
        avg=key=='Average'
        if avg:rows.append(r'\cmidrule{1-'+str(count)+'}')
        cells=[name if not avg else r'\textbf{Average}']
        for setting in ('full','cap10'):
            r=data[key,setting]
            if panel=='accuracy':
                cells.append(num(r['edge']))
                choices=('first','last','raw','Y','RT')
                high=max(float(r[x]) for x in choices)
                for x in choices:
                    value=num(r[x])
                    cells.append(r'\textbf{'+value+'}' if abs(float(r[x])-high)<1.e-9 else value)
            else:
                cells.extend(cell(r,k,k+'_lo',k+'_hi',avg) for k in ('Y_first','Y_raw','RT_Y'))
        rows.append(' & '.join(cells)+r'\\')
    (out/(fn+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf8')

