"""Recompute Table 13 and check the components of Fig. 3 and the two margin examples."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit('Run without -O')

def load(p):
    with (root / p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check(path, result):
    if '--write' in sys.argv:
        with (root / path).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, result[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(result)
    for row, stored in zip(result, load(path), strict=True):
        assert row.keys() == stored.keys()
        for k, v in row.items():
            if isinstance(v,str):
                assert v == stored[k]
            else:
                assert abs(float(stored[k])-v)<1e-8, (k,v,stored[k])

def rate_ci(x, y):
    assert y.min()>0
    return np.percentile(100*x/y,[2.5,97.5])

def draws(rows, rng, mode, method=None):
    # Use the original ordered groups of joint outcomes, without expanding requests.
    fields = [x+y for x in 'NFR' for y in 'EST']
    freq = defaultdict(Counter)
    for row in rows:
        if mode=='nine':
            code=tuple(int(row[k]) for k in fields)
        else:
            code=tuple(incidence(row,method))
        freq[int(row['label'])][code]+=int(row['n'])
    total = 0
    for i in sorted(freq):
        keys = sorted(freq[i])
        cnt = np.array([freq[i][k] for k in keys])
        w = rng.multinomial(cnt.sum(),cnt/cnt.sum(),size=10000)
        values = np.array(keys) if mode!='nine' else np.array(
            [incidence(dict(zip(fields,v)), 'N')+incidence(dict(zip(fields,v)), 'F') for v in keys])
        total += w @ values
    return total

def incidence(r,x):
    a,b,c,d = [int(r[k]) for k in [x+'E','RE',x+'T','RT']]
    good, bad = a*b, (1-a)*(1-b)
    return [good,bad,good*(d-c),bad*(d-c)]

def stats(rows, x):
    c = Counter()
    for r in rows:
        a,b,l,h = [int(r[k]) for k in [x+'E','RE',x+'T','RT']]
        m=int(r['n'])
        c['n']+=m
        c['I']+=m*((h-b)-(l-a))
        c['fix_X']+=m*l*(1-a)
        c['loss_X']+=m*a*(1-l)
        c['fix_R']+=m*h*(1-b)
        c['loss_R']+=m*b*(1-h)
        if a==b==1:
            c['n11']+=m
            c['only_X']+=m*(1-l)*h
            c['only_R']+=m*(1-h)*l
            c['both']+=m*(1-l)*(1-h)
            c['P']+=m*(h-l)
        elif a==b==0:
            c['n00']+=m
            c['Q']+=m*(h-l)
            c['X_corrected']+=m*l
            c['R_corrected']+=m*h
        else:
            c['n_dis']+=m
            c['U']+=m*((h-b)-(l-a))
            c['U_Xstart' if a else 'U_Rstart']+=m*((h-b)-(l-a))
    assert c['n11']+c['n00']+c['n_dis']==c['n']
    assert c['P']==c['only_X']-c['only_R']
    assert c['Q']==c['R_corrected']-c['X_corrected']
    assert c['I']==c['P']+c['Q']+c['U']==c['fix_R']-c['fix_X']+c['loss_X']-c['loss_R']
    return c

rows = load('../interpolation/joint.csv')
acid = load('acid.csv')
prior={(r['task'],r['budget'],r['other']):r for r in load('original_rates.csv')}
prior_d={(r['budget'],r['ref']):r for r in load('original_contrasts.csv')}
original={(r['panel'],r['setting'],r['pair']):int(r['interaction']) for r in load('../interpolation/table13.csv')}
tasks=['BANKING77','Curekart','HWU64','QIC','SNIPS','SOFMattress','MICCS']
rng=np.random.default_rng(20261221)
draw={}
for t in tasks:
    for b in ('full','cap10'):
        draw[t,b]=draws([r for r in rows if (r['task'],r['budget'])==(t,b)],rng,'nine')
for b in ('full','cap10'):
    draw['Six',b]=sum(draw[t,b] for t in tasks[:-1])
flows, protection, dominance=[],[],[]
for p in ('MICCS','Six','ACID'):
    for b in ('cap10','full'):
        rs=([r for r in acid if r['budget']==b] if p=='ACID' else
            [r for r in rows if r['budget']==b and (r['task']=='MICCS')==(p=='MICCS')])
        for x in ('N' if p=='ACID' else 'NF'):
            c=stats(rs,x)
            key=dict(panel=p,setting=b,X=x)
            assert c['n']=={'Six':5421,'MICCS':8800,'ACID':11042}[p]
            flows.append(dict(**key,**{k:c[k] for k in
              'n n11 n00 n_dis P Q U I U_Xstart U_Rstart X_corrected R_corrected fix_X loss_X fix_R loss_R'.split()}))
            if p=='ACID':
                continue
            assert c['I']==original[p,b,'R'+x]
            start=0 if x=='N' else 4
            n11,_,P,_=draw[p,b][:,start:start+4].T
            lo,hi=rate_ci(P,n11)
            px=100*c['P']/c['n11']
            u=prior[p,b,x]
            assert (c['n11'],c['only_X'],c['only_R'],c['both'],c['P'])==tuple(
                int(u[k]) for k in 'den only_other only_R both_lost saved'.split())
            np.testing.assert_allclose([px,lo,hi],[float(u[k]) for k in ('pp','lo','hi')],atol=1e-8)
            protection.append(dict(**key,n11=c['n11'],only_X=c['only_X'],only_R=c['only_R'],
                       both=c['both'],lost_X=c['both']+c['only_X'],lost_R=c['both']+c['only_R'],
                       P=c['P'],rate=px,lo=lo,hi=hi))
            if p=='MICCS':
                n11,n00,P,Q=draws(rs,np.random.default_rng(4902),'four',x).T
                assert n11.min()>0 and n00.min()>0
                d=100*(c['P']-c['Q'])/c['n']
                dr=100*(c['P']/c['n11']-c['Q']/c['n00'])
                lo,hi=np.percentile(100*(P-Q)/c['n'],[2.5,97.5])
                clo,chi=np.percentile(100*(P/n11-Q/n00),[2.5,97.5])
                u=prior_d[b,x]
                np.testing.assert_allclose([d,lo,hi,dr,clo,chi],
                    [float(u[k])for k in 'total lo hi conditional clo chi'.split()],atol=1e-8)
                dominance.append(dict(**key,P=c['P'],Q=c['Q'],pool=d,lo=lo,hi=hi,group=dr,clo=clo,chi=chi))
check('table16.csv',flows)
check('table17a.csv',protection)
check('table17b.csv',dominance)
print('PASS Table 13 subgroup cross-checks and 12 archived paired intervals.')

groups=load('quartiles.csv')
for r in groups:
    assert sum(int(r[k]) for k in ('N_lost_only','R_lost_only','both_lost','both_kept'))==int(r['n'])
assert [int(r['N_lost_only'])-int(r['R_lost_only']) for r in groups]==[75,13,0,0]
assert [sum(int(r[k]) for r in groups)for k in ('n','N_lost_only','R_lost_only','both_lost')]==[
    protection[0][k] for k in ('n11','only_X','only_R','both')]
terms=load('margin_terms.csv')
for t in terms:
    u=next(r for r in protection if (r['panel'],r['setting'],r['X'])==('MICCS',t['budget'],t['comparator']))
    m=int(t['count'])
    assert m==sum(int(t[k]) for k in ('initial','reference','rival','ties'))
    col='only_R' if t['lost_by']=='R' else 'only_X'
    assert int(t['only_reference_differs'])<=int(t['reference'])
    assert int(t['only_rival_differs'])<=int(t['rival'])
    if t['subset']=='both':
        assert int(t['n11'])==u['n11'] and m==u[col]
    else:
        assert 0<int(t['n11'])<=u['n11'] and m<=u[col]
examples=load('examples.csv')
assert [(s['example'],s['selector']) for s in examples]==[('492','N'),('492','R'),('543','N'),('543','R')]
for r in examples:
    e,g,a,m=[float(r[k]) for k in ('mE','g_ref','a_rival','mT')]
    assert e>0 and abs(e+g-a-m)<1e-10 and (m>0)==((r['example']=='492')==(r['selector']=='R'))
for i,k in ((0,'a_rival'),(2,'g_ref')):
    for field in ('mE',k):
        assert abs(float(examples[i][field])-float(examples[i+1][field]))<1e-10
print('PASS Fig. 3 totals and margin identities for both examples (aggregate checks).')

# Keep the final paired decisions fixed when asking which were already different at H.
r0=[r for r in rows if r['task']=='MICCS' and r['budget']=='cap10' and r['RE']==r['NE']=='1']
hpatterns=[]
for loser,winner in [('N','R'),('R','N')]:
    sub=[r for r in r0 if r[loser+'T']=='0' and r[winner+'T']=='1']
    nt=sum(int(r['n']) for r in sub)
    vals=Counter()
    for r in sub:
        vals[r[loser+'H'],r[winner+'H']]+=int(r['n'])
    hpatterns.append(dict(lost_by=loser,kept_by=winner,n=nt,already_different=vals['0','1'],
                          both_right=vals['1','1'],both_wrong=vals['0','0'],opposite=vals['1','0']))
    assert nt==sum(vals.values())==int(next(t['count'] for t in terms if t['budget']=='cap10' and
                 t['subset']=='both' and t['comparator']=='N' and t['lost_by']==loser))
assert [r['already_different'] for r in hpatterns]==[140,56]
check('segment.csv',hpatterns)
print('PASS Paired changes already present with the added sequential segment.')
