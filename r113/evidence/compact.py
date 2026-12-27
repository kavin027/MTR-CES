"""Shared helpers and an archived export. Use article.py to reproduce the current manuscript."""
from pathlib import Path
from statistics import fmean
import sys,csv,math
root=Path(__file__).resolve().parent
def load(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
reg=['full','cap10']
def mark(s):return r'\textbf{'+s+'}'
def row(a):return ' & '.join(a)+r'\\'
def exch():
    vals={(r['setting'],r['method']):r for r in load('selection/table7.csv') if r['task']=='Mean'}
    for method,name in [('NT','Near3'),('FT','$FT$'),('RT','MTR-CES')]:
        cells=[name]
        for s in reg:
            r=vals[s,method]
            a,b,g,lo,hi=[float(r[k]) for k in ('original','reassigned','drop','p025','p975')]
            assert math.isclose(a-b,g,abs_tol=1e-9)
            cells += [f'{a:.2f}',f'{b:.2f}',f'{g:.2f}'+r'\,[%0.2f, %0.2f]'%(lo,hi)]
        yield row(cells)
def completion():
    data={(r['dataset'],r['setting']):r for r in load('coverage/certificates.csv')}
    cnt=load('coverage/decisions.csv')
    assert len(cnt)==16 and [sum(int(r[k]) for r in cnt) for k in ('n','changed','switch','scan')]==[50526,39304,10,45490]
    for r in cnt:
        for k,l in [('changed','any'),('switch','switch'),('scan','scan')]:
            assert math.isclose(100*int(r[k])/int(r['n']),float(data[r['dataset'],r['setting']][l]),abs_tol=1e-9)
    for d in ['BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS','ACID','Average']:
        if d=='Average':yield r'\midrule'
        cells=[dict(BANKING77='BANK',HWU64='HWU',Curekart='Cure',SOFMattress='SOF').get(d,d)]
        for s in reg:
            a,b,c,f=[float(data[d,s][k]) for k in ['any','switch','label_sides','scan']]
            cells.extend([f'{a:.2f}',f'{b:.3f}']+[(mark(t) if t==f'{max(c,f):.2f}' else t) for t in [f'{c:.2f}',f'{f:.2f}']])
        yield row(cells)
def mean(records,key,s):
    v=[float(r[key]) for r in records if r.get('dataset') not in ('Average','Mean') and r['setting']==s]
    assert len(v)==8
    return fmean(v)
def timed():
    data=load('matched8/panels.csv')
    methods=['Near3','FW3','FT','CES','FW4']
    assert len(set((r['task'],r['method'],r['setting']) for r in data))==len(data)==80
    x=[[mean([r for r in data if r['method']==m],k,s) for s in reg for k in ('acc','mr','search','text')] for m in methods]
    for name,values in zip(['Near3','FW3','$FT$','MTR-CES','FW4'],x):
        cells=[name]
        for i,v in enumerate(values):
            top=(max if i%4 in (0,1) else min)(r[i] for r in x)
            a=f'{v:.3f}' if i%4==2 else f'{v:.2f}'
            cells.append(mark(a) if v==top else a)
        yield row(cells)
def wider():
    t=load('wider/metrics.csv')
    f=load('fourth/table16.csv')
    for s,label in zip(reg,['Full','Cap-10']):
        for k,metric in [('acc','Acc.'),('mr','MR')]:
            x=[mean(t,m+'_'+k,s) for m in ['CES','C','A','Exact']]+[mean(f,k+'_'+m,s) for m in ['B4','Line4','H4']]
            assert math.isclose(x[0],mean(f,k+'_MTR-CES',s),abs_tol=1e-8)
            v=[u-x[0] for u in x[1:]]
            cols=[f'{a:+.2f}' for a in v]
            yield row([label if k=='acc' else '',metric]+[mark(a) if a==cols[v.index(max(v))] else a for a in cols])
if __name__=='__main__':
    for f,fn in [('matchrows',exch),('completion',completion),('timed',timed),('larger',wider)]:
        data='\n'.join(fn())+'\n'
        if len(sys.argv)>1:
            out=Path(sys.argv[1])
            path=out/(f+'.tex')
            if '--check' in sys.argv:assert data==path.read_text('utf8'),path.name
            else:path.write_text(data,encoding='utf8')
        else:print(f,data)
    print("Archived compact tables only. Use article.py to generate the current manuscript.")

