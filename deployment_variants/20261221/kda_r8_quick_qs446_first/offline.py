"""Fit ONLY 2/3-read weighted probes. Reference pricing via the frozen private panel."""
from pathlib import Path
import os,sys,json,hashlib,statistics
from plan import ROOT,variants,dump,write,readrows,BANDS
from qs_policy import Feedback
import numpy as np
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fit_more(a,extra,base,torch,fit):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 prior={};trained={};diffs=[]
 for f,model in base.items():
  local=[r for r in a if int(r['fold'])!=int(f)]
  dev=local+extra
  assert not set(model['test']).intersection(r['key'] for r in dev)
  assert set(model['train'])=={r['key'] for r in local} and set(model['external'])=={r['key'] for r in extra}
  prior[f]={b:[statistics.mean(int(r['L']>=j) for r in local if r['band']==b) for j in range(1,16)] for b in BANDS}
  x=np.array([r['prob'] for r in dev],'f');y=(np.array([r['L'] for r in dev])[:,None]>=np.arange(1,16)).astype('f')
  assert np.isfinite(x).all() and x.shape[1]==15
  for m in [2,3]:
   u=fit(x[:,:m].copy(),y,446,weight=1.).serialize()
   delta=max(np.max(np.abs(np.array(v)-np.array(model['heads'][str(m)][n]))) for n,v in u.items())
   assert delta<1e-5,(f,m,delta)
   diffs.append(float(delta))
   for w in (12,15,20):
    name=f'S{m}w{w}';trained.setdefault(name,{})[f]=fit(x[:,:m].copy(),y,446,weight=w/10).serialize()
 return dict(trained=trained,prior=prior,arms=variants(),unweighted_max_error=max(diffs))
def choices(name,data,r,base,models,feedback,predict,calibrated,route):
 v=data['arms'][name];kind=v['kind'];f=str(r['fold']);b=r['band'];x=r['prob'];u=models[f]
 assert r['key'] in u['test'] and r['key'] not in u['train']
 price=u['prices'][b]['charge']
 if kind=='parent':
  if name in ('Native3','Segmented3'):return 3,0
  k,a=route(x,base[f],u,b,name);return k,len(a)
 if kind=='online':
  key=(name,r['key'])
  if key not in feedback:feedback[key]=Feedback(data['prior'][f][b],price,v['epsilon'],r['key'],'r1')
  fd=feedback[key];k,_,_=fd.select()
  fd.observe(k,min(k,int(r['L'])));return k,0
 m=v['m'];n=0
 while True:
  n+=1
  h=base[f]['heads'] if v['weight']==1 else {str(m):data['trained'][name][f]}
  q=calibrated(predict(x[:m],h,m),*np.asarray(u['cal'][b][m-1],'f'))
  val=(1+q.cumsum()-np.asarray(price,'f')*np.float32(v['alpha']))[m-1:]
  k=int(val.argmax()+m)
  if kind=='probe':return 3,n
  if kind!='Strict' or k==m or m==14:return k,n
  m+=1
def replay(nx,dest,a,base,models,data,predict,calibrated,route):
 t={}
 for receipt in (nx/'price/receipts').glob('*.json'):
  d=get(receipt);assert d['protocol']==sha(nx/'protocol.json')
  for f,h in d['files'].items():
   if not f.endswith('.cost'):continue
   assert sha(nx/f)==h
   z=get(nx/f);ix=(z['key'],int(z['anchor']))
   assert ix not in t and len(z['wall'])==45
   t[ix]=[statistics.median(row['wall_ns'] for row in z['wall'] if row['step']==str(k)) for k in range(1,16)]
 assert len(t)==len(a)==246
 diag=os.environ.get('SINGLE_PATHS','')
 comparison={(z['key'],int(z['anchor']),z['variant']):int(z['k']) for z in readrows(diag)} if diag else {}
 if diag:assert len(comparison)==738
 out=[];actions=[];feedback={}
 for name,v in data['arms'].items():
  if name=='Native3':continue # fixed timings here are segmented only
  for band in BANDS:
   samples=sorted([r for r in a if r['band']==band],key=lambda r:(r['key'],int(r['anchor'])))
   N=T=N3=T3=reads=long=hit=0
   for r in samples:
    k,n=choices(name,data,r,base,models,feedback,predict,calibrated,route)
    ix=(r['key'],int(r['anchor']));L=r['L'];assert 1<=k<=15
    if diag and name in ('S1a100','S2a100','S3a100'):assert comparison[(*ix,name[:2])]==k
    N+=1+min(k,L);N3+=1+min(3,L);T+=t[ix][k-1];T3+=t[ix][2];reads+=n;long+=k>=4;hit+=k>=4 and L>=4
    actions.append(dict(band=band,key=ix[0],anchor=ix[1],method=name,k=k,reads=n))
   out.append(dict(band=band,method=name,n=len(samples),gross_vs_segmented3_pct=100*(N*T3/(N3*T)-1),
    us_available_per_round=(N*T3/N3-T)/len(samples)/1000,reads=reads,depth4plus=long,accepted4=hit))
 write(dest/'offline_actions.csv',actions);write(dest/'offline_gross.csv',out)
if __name__=='__main__':
 nx=Path(sys.argv[1]).resolve();dest=Path(sys.argv[2]).resolve()
 old=nx.parent/'kda_r8_p41_p42_20261221_0949'
 assert not (dest/'control.json').exists()
 manifest=get(nx/'manifest.json')
 for fn in ['models.json','panel.json','train.json']:assert sha(old/'frozen'/fn)==manifest['pre'][fn]
 assert sha(nx/'bundle/models.json')==get(nx/'bundle/ready.json')['sha']
 assert sha(nx/'frozen/models.json')==manifest['pre']['models.json']
 sys.path.insert(0,str(nx))
 import torch
 from reference import route,calibrated
 from math4 import predict
 import fit
 assert sha(nx/'fit.py')=='5c58b5af5bf35162c760cc34882cd5b84f3c74ce339dd00a58c73246a7d4ccfd'
 # Use an isolated, source-pinned copy with only the BCE weighting argument changed.
 code=(nx/'fit.py').read_text().replace('seed,epochs=31','seed,epochs=31,weight=1.').replace(
  'torch.nn.BCEWithLogitsLoss()', 'torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.]*3+[weight]*5+[1.]*7,dtype=torch.float32))')
 assert 'weight=1.' in code and 'pos_weight' in code
 ns=vars(fit).copy()
 exec(compile(code,'weighted_probe','exec'),ns)
 a=get(old/'frozen/panel.json');extra=get(old/'frozen/train.json');base=get(nx/'frozen/models.json')['C3']
 assert len(a)==246 and len(extra)==5756 and len(base)==4
 data=fit_more(a,extra,base,torch,ns['fit'])
 replay(nx,dest,a,base,get(nx/'bundle/models.json'),data,predict,calibrated,route)
 dump(dest/'control.json',data)
 print('CPU: 8 baseline fits checked, 24 probes, 43 segmented policies x 246 prefixes, no runtime overhead included')
