"""Table 9. Replay from paired correctness counts, without models or private inputs."""
from collections import Counter, defaultdict
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
import csv, sys
if not __debug__: raise SystemExit('Enable assertions.')
D=Path(__file__).resolve().parent
tasks='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
settings=('full','cap10')
rules='NFR'
fits='ESHT'
num=dict(zip(tasks,[3080,1076,224,345,448,248,8800,11042]))
classes=dict(zip(tasks,[77,64,7,11,20,20,17,175]))
def read(file):
    with (D/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(file,keys):
    data=read(file)
    tab={tuple(row[k] for k in keys.split()):row for row in data}
    assert len(data)==len(tab)
    return tab
def check(a,b):assert abs(float(a)-float(b))<1.e-9,(a,b)
def export(name,rows):
    if '--write' in sys.argv:
        with (D/name).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    for r,b in zip(rows,read(name),strict=True):
        assert r.keys()==b.keys()
        for k,v in r.items():
            if isinstance(v,str):assert v==b[k]
            else:check(v,b[k])
t6=index('../selection/table6.csv','setting task')
t10=index('../interaction/table10.csv','dataset setting pair')
t11=index('../paths/table11.csv','dataset setting step')
gains=index('../paths/gains.csv','dataset setting metric method')
mr_steps=index('../paths/mr_steps.csv','dataset setting step selector')
old=index('../interpolation/table12.csv','panel setting selector')
records=defaultdict(list)
labels=defaultdict(Counter)
for name in ['../interpolation/joint.csv','../paths/acid_paths.csv']:
    for r in read(name):
        t,s,c,n=r['task'],r['budget'],int(r['label']),int(r['n'])
        assert t in tasks and s in settings and n>0
        assert (t=='ACID')==('acid_paths' in name)
        # The two files have different column orders.
        flags={x+y:int(r[x+y]) for x,y in product(rules,fits)}
        assert set(flags.values())<={0,1}
        labels[t,s][c]+=n
        records[t,s].append((c,n,flags))
for t in tasks:
    assert labels[t,'full']==labels[t,'cap10']
    assert sum(labels[t,'full'].values())==num[t] and len(labels[t,'full'])==classes[t]
assert sum(sum(w.values()) for w in labels.values())==50526
scores={}; rows=[]; changes=[]
def add(t,s,x,d):
    scores[t,s,x]=d
    row=dict(dataset=t,setting=s,selector=x)
    for metric in ['acc','mr']:
        for k in fits:row[metric+'_'+k]=float(d[metric,k])
        delta=d[metric,'T']-d[metric,'E']
        ref=gains[t,s,metric,x]
        check(delta,ref['pp'])
        row[metric+'_gain']=float(delta)
        for k in ['lo','hi']:row[metric+'_'+k]=float(ref[k])
        ref=t6[s,'Mean' if t=='Average' else t]
        check(d[metric,'T'],ref[dict(N='Near3',F='FT',R='CES')[x]+'_'+metric])
        if x=='F':check(d[metric,'S'],ref['FW3_'+metric])
    for a,b in ('EH','HT'):
        check(d['acc',b]-d['acc',a],t11[t,s,a+b][x])
        check(d['mr',b]-d['mr',a],mr_steps[t,s,a+b,x]['pp'])
    rows.append(row)
for s in settings:
    for t in tasks:
        hist=labels[t,s]
        for x in rules:
            d={}
            for k in fits:
                hit=Counter()
                for c,n,m in records[t,s]:hit[c]+=n*m[x+k]
                d['acc',k]=Fr(100*sum(hit.values()),num[t])
                d['mr',k]=sum(Fr(100*hit[c],hist[c]) for c in hist)/len(hist)
                if t=='MICCS' and s=='cap10':
                    a=old[t,s,x]
                    assert int(a[k])==sum(hit.values())
                    check(d['mr',k],a['MR_'+k])
            add(t,s,x,d)
            for j,k in ('ET','SH','EH','HT','ST'):
                fix=sum(n for c,n,m in records[t,s] if m[x+k]>m[x+j])
                loss=sum(n for c,n,m in records[t,s] if m[x+k]<m[x+j])
                assert Fr((fix-loss)*100,num[t])==d['acc',k]-d['acc',j]
                changes.append(dict(dataset=t,setting=s,selector=x,step=j+k,n=num[t],fixes=fix,losses=loss,
                                    acc_pp=float(d['acc',k]-d['acc',j]),mr_pp=float(d['mr',k]-d['mr',j])))
    for x in rules:
        add('Average',s,x,{k:sum(scores[t,s,x][k] for t in tasks)/8 for k in scores[tasks[0],s,x]})
    for t,x in product(tasks+['Average'],'NF'):
        r=scores[t,s,'R'];z=scores[t,s,x]
        u=t10[t,s,'R'+x]
        check(r['acc','E']-z['acc','E'],u['edge'])
        check(r['acc','T']-z['acc','T'],u['final'])
        for m in ('acc','mr'):
            v=r[m,'T']-r[m,'E']-z[m,'T']+z[m,'E']
            check(v,gains[t,s,m,'R'+x]['pp'])
            if m=='acc':check(v,u['interaction'])
assert len(rows)==54 and len(changes)==240
export('table9.csv',rows)
export('counts.csv',changes)
for x in rules:
    for s in settings:
        z=[r for r in changes if r['selector']==x and r['setting']==s and r['step']=='ET']
        sh=sum(r['fixes']+r['losses'] for r in changes if r['selector']==x and r['setting']==s and r['step']=='SH')
        print(s,x,'positive T-E (Acc, MR)',*[sum(r[m]>0 for r in z) for m in ['acc_pp','mr_pp']], 'S/H correctness differences',sh)
print('PASS Table 9. All 50,526 decisions, 432 metric values, equal-weight means and matched references.')

