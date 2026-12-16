from pathlib import Path
import os,csv,json,numpy as np,hashlib,sys
src=Path(__file__).resolve().parent
root=src.parents[2]
u=Path(os.getenv('ABL_RUN',root/'run/gdn_mtp_v3_component_ablation_20261216'))
w=Path(os.getenv('ABL_RESULTS',root/'results/gdn_mtp_v3_component_ablation_20261216'))
inp=Path(os.getenv('ABL_INPUT',u/'input'))
for p in [u,w,u/'models',u/'paths',u/'oof']:p.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text())
def js(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda t:t.tolist())+'\n')
def csvin(p):return list(csv.DictReader(p.open()))
def csvout(p,rows):
 rows=list(rows)
 with p.open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');wr.writeheader();wr.writerows(rows)
def data(p):
 with np.load(inp/p) as f:return {k:f[k][:2852] for k in f.files}
ds=data('strict.npz');old=data('initial.npz');prior=data('prior.npz')
N=len(ds['n']);g8,g32=GG=('speed8','speed32')
G,X,Y,T,ctx,F,L,K,ID,H=[ds[k] for k in 'group x n t ctx fold L key prompt_id clocks'.split()]
Y=Y.astype(float);z=np.arange(1,16);truth=L[:,None]>=z
def rate(n,t):return n.sum()/t.sum()
def opt(n,t):
 r=120.;ii=np.arange(len(n))
 for _ in range(100):
  kk=(n-r*t).argmax(1);q=rate(n[ii,kk],t[ii,kk])
  if abs(q-r)<1e-10:return kk+1
  r=q
 raise ValueError('ratio')
def spec(g,f):return read(inp/f'{g}-{f}.json')
def I(g,b=15):return np.where(((G==g) if g!='all' else np.ones(N,bool))&((b>>F)&1).astype(bool))[0]
def pick(x,k):return x[np.arange(len(k)),k-1]
