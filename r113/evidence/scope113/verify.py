"""Check the joint envelope, Table 9 and label resolution without inference."""
import numpy as np,csv,gzip,hashlib,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent
if not __debug__: raise SystemExit('Enable assertions.')
used={}
def read(f):
    p=E/f
    used[f]=hashlib.sha256(p.read_bytes()).hexdigest()
    with (gzip.open if f.endswith('.gz') else open)(p,'rt',encoding='utf-8-sig') as h:return list(csv.DictReader(h))
a=read('support107/directions.csv')
b=read('witness106/open.csv')
assert len(a)==len(b)==10000
for x,y in zip(a,b):
    assert all(x[k]==y[k] for k in ('setting','catalog','pattern','third_in_outside'))
def arr(f,key):return np.array([float(z[key]) for z in f])
se=np.array([z['setting'] for z in a])
cat=np.array([z['catalog'] for z in a])
L,s=arr(a,'edge_sq'),arr(a,'t')
g,xi=L*s*s,1-s*(1-s)*L
De=arr(a,'D_edge')
sigma=1-(De+g)/2
d,fc,rem=[arr(b,k) for k in ['delta_R','joint_gain','G']]
p=3*(g/2)**(2/3)
B=np.where(g<=.25,p,np.where(g<.5,4*g*(1-g),1.))
cap=1-sigma**2
eta=np.minimum(B,cap)-g
pre=eta-eta**2*(1+xi*(1-eta/2))/4
post=np.minimum(eta,(2-xi)*np.sqrt(d)+xi*d)-fc
base=np.minimum(pre,post)
obs=rem-fc
assert min(d)>0 and np.min(obs)>=-1e-10

def joint(x,v):
    """For cosine x and segment gain v, return the envelope and optimizing w,j."""
    S=1-x*x
    assert -1<=x<=1 and 0<=v<=S+1e-10
    if S==0 or v==0: return 0.,0.,0.
    if v>=S/2: return S,S,S
    if v>=S/(2*(2-x)): return 4*v*(1-v/S),2*v,2*v
    def deriv(w):
        return 2-w/(1-x)-(w*w/v-w)*(2*w/v-1)/(1+x)
    lo,hi=2*v,2.
    assert deriv(lo)>-1e-11 and deriv(hi)<0
    for _ in range(65):
        mid=(lo+hi)/2
        if deriv(mid)>0: lo=mid
        else: hi=mid
    w=(lo+hi)/2
    j=w*w/(2*v)
    return 2*w-w*w/(2*(1-x))-2*(j-w/2)**2/(1+x),w,j

def sharpness():
    count=0
    for x in np.linspace(-.99,.99,67):
        S=1-x*x
        for v in list(S*np.linspace(.01,1.,51))+[S/(2*(2-x)),S/2]:
            val,w,j=joint(x,v)
            if v>=S/2: j=w=2*v
            anchor=np.array([1.,0,0])
            q=np.array([x,np.sqrt(S),0.])
            u=np.array([-j,(w-j*(1-x))/np.sqrt(S),0.])
            assert 2*j-u@u>=-1e-10
            e=np.array([0.,0.,np.sqrt(max(0,2*j-u@u))])
            vs=np.array([anchor,anchor+u+e,anchor+u-e])
            assert np.max(abs(np.linalg.norm(vs,axis=1)-1))<1e-10
            assert np.max(vs@q)<=x+1e-10
            z=anchor+min(1.,S/(2*v))*u
            assert np.max((vs-z)@(q-z))<1e-10
            assert abs((q-anchor)@(q-anchor)-(q-z)@(q-z)-val)<1e-10
            for pt in vs[1:]:
                dr=pt-anchor
                y=anchor+np.clip((q-anchor)@dr/(dr@dr),0,1)*dr
                assert abs((q-anchor)@(q-anchor)-(q-y)@(q-y)-v)<1e-10
                # The collapsed registry has the same observed pair and only this segment.
                assert np.max((np.array([anchor,pt,anchor])-y)@(q-y))<1e-10
            count+=1
    assert abs(joint(.5,.25)[0]-2/3)<1e-10
    assert all(joint(x,0.)[0]==0. for x in (-1.,-.3,1.))
    return count

tight=np.array([joint(x,v)[0] for x,v in zip(sigma,g)])-g
assert np.max(tight-eta)<1e-10 and np.min(tight-rem)>-1e-10
tight_pre=tight-tight**2*(1+xi*(1-tight/2))/4
tight_post=np.minimum(tight,(2-xi)*np.sqrt(d)+xi*d)-fc
bound=np.minimum(tight_pre,tight_post)
assert np.min(bound-obs)>-1e-10 and np.max(bound-base)<1e-10
margin=rem-arr(b,'rho')
assert np.min(margin)>1e-10
# Replacing the anchored winner's partners by the best edge and copies
# of its anchor makes the observed best rival strictly closer.
assert np.min(De-arr(a,'D_rival'))>1e-10
assert np.max(De-rem-arr(a,'D_rival')) < -1e-10
assert np.max(np.abs(arr(a,'D_rival')-(De-arr(b,'rho'))))<1e-10
rows=read('risk106/costs.csv.gz')
flags=read('parser105/outcomes.csv')
output={'sides':{},'dl':{},'offline_margin':{},'inputs':used,'sharpness':sharpness()}
for st in ('full','cap10'):
    mask=se==st

    def med(x):return float(np.median(x[mask]))
    def num(x):return int(np.sum(x[mask]))
    output['offline_margin'][st]=dict(n=int(mask.sum()),tighter=num(eta-tight>1e-12),
        median_old_eta=med(eta),median_new_eta=med(tight),median_old_U=med(base),median_new_U=med(bound),
        tighter_U=num(base-bound>1e-12),median_mu=med(margin),old_pass=num(base+1e-10<margin),
        new_pass=num(bound+1e-10<margin),actual_pass=num(obs+1e-10<margin),exact=num(obs<=1e-10),
        max_error_fraction=float(np.max(obs[mask]/bound[mask])))
    rs=[v for v in rows if v['setting']==st]
    known=np.array([v['catalog'] for v in rs])
    scale=np.zeros(len(rs))
    for c in set(known):scale[known==c]=100/8/(known==c).sum()
    def tr(x,y):return ((arr(rs,'m_A')-arr(rs,'u_'+x)+arr(rs,'nu_'+y))>0).astype(int)
    Rw,FT=tr('R','R'),tr('FT','FT')
    assert np.array_equal(FT,arr(rs,'correct_FT')) and np.array_equal(Rw,arr(rs,'correct_R'))
    ans={}
    for opp in ('FT','I','N'):
        ori=tr(opp,opp)
        own=tr('R',opp)
        rival=tr(opp,'R')
        T=(own-ori+Rw-rival)*.5
        V=Rw-ori-T
        diff=Rw-ori
        changed=diff!=0
        neutral=(~changed)&(T!=0)
        def dec(mask):
            return dict(n=int(mask.sum()),own=float((scale*T)[mask].sum()),rival=float((scale*V)[mask].sum()),net=float((scale*diff)[mask].sum()),fix=int(((diff==1)&mask).sum()),loss=int(((diff==-1)&mask).sum()))
        ans[opp]={k:dec(m) for k,m in [('all',Rw>=0),('fix',diff==1),('loss',diff==-1),('unchanged',~changed),('flips',changed),('offset_unchanged',neutral),('both_right',neutral&(Rw==1)),('both_wrong',neutral&(Rw==0))]}
        if opp=='FT':
            assert np.all(T*diff>=0) and np.all(V*diff>=0)
            ans[opp]['per_catalog']={c:dec(known==c) for c in sorted(set(known))}
            ans[opp]['pooled_pp']=float(diff.mean()*100)
            ans[opp]['excess']={k:float(scale@arr(rs,k)/100) for k in ['u_FT','u_R','nu_FT','nu_R']}
            ans[opp]['annotated_gain_despite_loss']=int(((diff<0)&(arr(rs,'u_R')<arr(rs,'u_FT')-1e-10)).sum())
            ans[opp]['other6_pp']=float(np.mean([100*diff[known==c].mean() for c in sorted(set(known)) if c not in ('MICCS','ACID')]))
    output['sides'][st]=ans
    rs=[v for v in flags if v['budget']==st]
    labs=np.array([z['task'] for z in rs])
    n=arr(rs,'n')
    sc=np.array([100./8/n[labs==c].sum() for c in labs])
    val=n*(arr(rs,'RT')-arr(rs,'DLNR_new'))
    fail=np.array([z['DLNR_state'] in ('ambiguous','unresolved') for z in rs])
    output['dl'][st]={key:{'count':int(n[mask].sum()),'net_count':int(val[mask].sum()),'contrib_pp':float(sc[mask]@val[mask])}for key,mask in [('unresolved',fail),('resolved',~fail),('total',n>0)]}

path=D/'results.json'
if '--write' in sys.argv:
    path.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8')
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,str):assert a==b
    else:assert abs(a-b)<=1e-10,(a,b)
compare(output,json.loads(path.read_text(encoding='utf8')))
print("PASS Joint envelope, offline margins and paired decisions",output['sharpness'])
