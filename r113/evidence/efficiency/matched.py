"""One CPU thread. Supply --inputs with TASK.npz (x,q,cuts,gold,queries,pred), --en, --zh local BGE directories."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,time,platform,csv,json,gc,argparse,hashlib
from pathlib import Path
import numpy as np
from readouts import segment,face,guarded,coordinate_scores,njit
M=['Near3','FW3','FT','CES','FW4']
@njit
def one(d,L,x,q,k,mic):
 i=d.argmin();m=len(d)
 if m==1:return d[i]
 j=-1;z=-1;t=0.;edge=d[i];vmin=np.inf
 if k==0:
    for v in range(m):
        if i==v:continue
        if j<0 or d[v]<d[j]:z=j;j=v
        elif z<0 or d[v]<d[z]:z=v
    if z<0:return segment(d[i],d[j],L[i,j])[0]
    return face(d,L,i,j,z,x,q)
 for v in range(m):
    if k==3:
        if v==i:continue
        key=segment(d[i],d[v],L[i,v])[0]
    else:key=d[v]-L[i,v] if mic else -.5*(d[i]+L[i,v]-d[v])
    if key<vmin:j=v;vmin=key
 edge,t=segment(d[i],d[j],L[i,j])
 if m==2 or t<=0 and k!=3:return edge
 c=t*(1.-t)*L[i,j];vmin=np.inf;ell=0.
 for v in range(m):
    if k==3 and (v==i or v==j):continue
    ll=(1.-t)*L[i,v]+t*L[j,v]-c
    if k==3:key=segment(edge,d[v],ll)[0]
    else:key=d[v]-ll if mic else -.5*(edge+ll-d[v])
    if key<vmin:z=v;vmin=key;ell=ll
 if k!=3:
    s,h=segment(edge,d[z],ell)
    if k==4 and h>0:
        # One further standard FW update. Revisited vertices are allowed.
        w=-1;nextlength=0.;vmin=np.inf
        for v in range(m):
            length=(1.-t)*L[i,v]+t*L[j,v]-c
            cur=(1.-h)*length+h*L[z,v]-h*(1.-h)*ell
            key=d[v]-cur if mic else -.5*(s+cur-d[v])
            if key<vmin:w=v;vmin=key;nextlength=cur
        return segment(s,d[w],nextlength)[0]
    if k==4 or h<=0 or z==i or z==j:return s
    if k==1:return s
 return min(edge,face(d,L,i,j,z,x,q))
@njit
def classify(q,x,cuts,mat,offsets,k,mic):
 d=2.-2.*(x@q);loss=np.inf;win=-1
 for c in range(len(cuts)-1):
    a,b=cuts[c],cuts[c+1];n=b-a
    val=one(d[a:b],mat[offsets[c]:offsets[c+1]].reshape((n,n)),x[a:b],q,k,mic)
    if val<loss:win=c;loss=val
 return win

def index(x,cuts):
 parts=[]
 for l,r in zip(cuts,cuts[1:]):
    V=x[l:r];g=np.maximum(0.,2.-2.*(V@V.T));np.fill_diagonal(g,0);parts.append(g.ravel())
 return np.concatenate(parts),np.r_[0,np.cumsum(np.diff(cuts)**2)]

def main():
 ap=argparse.ArgumentParser()
 for name in ('inputs','en','zh','e5','out'):ap.add_argument('--'+name,type=Path,required=True)
 ap.add_argument('--cpu',type=int,required=True)
 ap.add_argument('--tasks',nargs='+',required=True)
 a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 import psutil
 psutil.Process().cpu_affinity([a.cpu])
 import torch,transformers,numba
 from transformers import AutoModel,AutoTokenizer
 from threadpoolctl import threadpool_limits
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 with torch.inference_mode(),threadpool_limits(1):
  for task in a.tasks:
   mic=(task=='MICCS')
   model=a.e5 if mic else a.zh if task=='QIC' else a.en
   print('MODEL',task,time.strftime('%H:%M:%S'),flush=True)
   tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
   net=AutoModel.from_pretrained(model,local_files_only=True).cpu().eval().float()
   def encode(text):
        batch=tok(('query: ' if mic else '')+str(text),return_tensors='pt',truncation=True,max_length=512)
        h=net(**batch).last_hidden_state
        if mic:
            mask=batch['attention_mask']
            v=(h.masked_fill(~mask[...,None].bool(),0.).sum(1)/mask.sum(1)[:,None])[0]
        else:v=h[0,0]
        v=v.double().numpy()
        return v/np.linalg.norm(v)
   for setting in ('full','cap10'):
    tag=task+'-'+setting
    D=np.load(a.inputs/(tag+'.npz'));x,Q,cuts,G,U,P=[np.ascontiguousarray(D[c]) for c in ('x','q','cuts','gold','queries','pred')]
    if mic and P.shape[1]==4:
        # Supply any missing FW4 outputs by the reference update on stored vectors.
        P=np.column_stack((P,np.load(a.inputs/(tag+'-fw4.npy'))))
    assert P.shape==(len(G),5)
    inds=np.linspace(0,len(Q)-1,128,dtype=int)
    mat,offsets=index(x,cuts)
    def call(i,k,raw):
        q=encode(U[i]) if raw else Q[i]
        return classify(q,x,cuts,mat,offsets,k,mic)
    for i in inds[:3]:
        for k in range(5):
            for raw in (False,True):call(i,k,raw)
    vpred=np.array([[call(i,k,False) for k in range(5)] for i in inds])
    assert np.array_equal(vpred,P[inds]),(tag,'vector mismatch',np.where(vpred!=P[inds]))
    meta=dict(cpu=platform.processor(),os=platform.platform(),torch=torch.__version__,numba=numba.__version__,transformers=transformers.__version__,numpy=np.__version__,threads=torch.get_num_threads(),core=a.cpu,x=hashlib.sha256(x.tobytes()).hexdigest(),q=hashlib.sha256(Q.tobytes()).hexdigest(),index_bytes=x.nbytes+mat.nbytes+cuts.nbytes+offsets.nbytes)
    (a.out/(tag+'.json')).write_text(json.dumps(meta,indent=2))
    dest=a.out/(tag+'.csv')
    startrep=0
    if dest.exists():
        with dest.open() as f: rr=list(csv.DictReader(f))
        startrep=len(rr)//1280
        if len(rr)%1280:raise RuntimeError('incomplete pass')
        if startrep>=3:continue
    print('START',tag,time.strftime('%H:%M:%S'),flush=True)
    with dest.open('a',newline='') as f:
        w=csv.writer(f)
        if not startrep:w.writerow(['row','rep','slot','method','mode','ns','match','hit','reference_hit'])
        gc.collect();gc.disable()
        for rep in range(startrep,3):
            for j,i in enumerate(inds[::-1] if rep==1 else inds):
                for slot in range(5):
                    k=(j+rep+slot)%5
                    for hh in range(2):
                        raw=bool((hh+j+rep+slot)%2)
                        start=time.perf_counter_ns()
                        pred=call(i,k,raw)
                        ns=time.perf_counter_ns()-start
                        w.writerow([i,rep,slot,M[k],'raw' if raw else 'cached',ns,int(pred==P[i,k]),int(pred==G[i]),int(P[i,k]==G[i])])
                if j%16==15:f.flush()
            print(tag,rep+1,time.strftime('%H:%M:%S'),flush=True)
        gc.enable()
    D.close()
   del net,tok
if __name__=='__main__':main()
