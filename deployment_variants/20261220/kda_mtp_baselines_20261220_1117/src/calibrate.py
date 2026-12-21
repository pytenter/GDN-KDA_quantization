"""Training-only policy grid. The decision is frozen before any evaluation."""
import json,os,csv,sys,random,hashlib,math
from pathlib import Path
from runner import rows,put,read,h,ids
DV=[.7,.8,.85,.9]
SP=[.1,.3,.5,.7,.9]
SV=[.2,.4,.6,.8,1.2,1.6,2.4,3.2,.8623298687114018]
GRID={**{'dv_'+str(i):dict(alpha=a) for i,a in enumerate(DV)},
      **{'specpp_'+str(j*5+i):dict(D=d,h=t) for j,d in enumerate((0,3)) for i,t in enumerate(SP)},
      **{'svip_'+str(i):dict(H=t) for i,t in enumerate(SV)}}
def schedule():
 val=[r for r in rows('results/extra_inputs.csv') if int(r['fold'])==0]
 assert len(val)==32
 val.sort(key=lambda r:(r['group'],h(r['key'].encode())))
 order=list(GRID)
 random.Random(446).shuffle(order)
 for i,r in enumerate(val):
  n=(11*i)%len(order);a=order[n:]+order[:n]
  for j,name in enumerate(a[::(-1 if i%4 in [1,2] else 1)]):
   yield dict(key=r['key'],label=name,gpu=i%2,index=i*23+j,id=r['key']+'-'+name)
def freeze():
 assert len(GRID)==23
 tasks=list(schedule())
 assert len({j['id'] for j in tasks})==736
 conf=dict(grid=GRID,tasks=tasks,seed=446,cap=192,holdout='train.fold==0',winner='max sum(n-first)/sum(decode_ns), ties lower D and threshold',budget='one live request per candidate per training-validation prompt')
 path=Path('frozen/grid.json')
 if path.exists():assert read(path)==conf
 else:put(path,conf)
def fit():
 import torch
 from extheads import Head
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090'
 torch.backends.cuda.matmul.allow_tf32=False
 old={r['key']:r for r in rows('fixed/extra_receipts.csv')}
 meta=rows('results/extra_inputs.csv')
 samples=[];xs=[];ys=[];fold=[];attempts=set()
 for row in meta:
  key=row['key'];path=Path('private/extra')/(key+'.json')
  receipt=read('raw/train/'+key+'.json');attempts.add(receipt['attempt'])
  assert receipt['json']==h(path.read_bytes()) and receipt['head']==h(path.with_suffix('.pt').read_bytes())
  obj=torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu')
  doc=read(path);assert doc['input_sha']==row['ling_sha256'] and ids(doc['ids'])==doc['output_sha']
  x=obj['features'];y=obj['labels'];assert x.ndim==2 and x.shape[0]==len(y)==receipt['positions']
  assert x.dtype==torch.bfloat16 and x.shape[1]==receipt['width'] and obj['fold']==int(row['fold'])
  labels=[]; pos=1
  for step in doc['trace']['rounds']:
   cand=step['candidate'];tgt=step['pred']
   assert step['xerr']==0 and step['before']==pos and cand[0]==doc['ids'][pos-1]
   for u,v in zip(cand[1:1+min(14,step['N'])],tgt):
    labels.append(int(u==v))
    if u!=v:break
   pos+=step['N']
  assert pos==doc['n'] and y.tolist()==labels and sum(labels)==receipt['positive']
  samples.append(dict(**receipt,prior_equal=doc['output_sha']==old[key]['output_sha'],n_rounds=len(doc['trace']['rounds'])))
  xs.append(x);ys.append(y);fold.extend([obj['fold']]*len(y))
 assert len(samples)==128
 for a in attempts:assert read('ops/'+a+'/pass.json')['ok'] and int(Path('ops/'+a+'/exit.rc').read_text())==0
 X=torch.cat(xs).cuda();Y=torch.cat(ys).cuda();F=torch.tensor(fold,device='cuda')
 width=X.shape[1];assert torch.isfinite(X).all() and len(X)==len(Y)==len(F)
 summary=dict(width=width,positions=len(Y),positive=int(Y.sum()),validation_positions=int((F==0).sum()),train_prompts=96,validation_prompts=32,training=samples,prior_equal=sum(s['prior_equal'] for s in samples),loss=[],sha={},seed=446,weights=[6,1],batch=256,optimizer='AdamW lr=1e-4 weight_decay=0.01',epochs=5)
 for part in ('fold','all'):
  idx=torch.where(F!=0 if part=='fold' else F>=0)[0]
  for D in (0,3):
   torch.manual_seed(446);g=torch.Generator(device='cuda').manual_seed(446)
   m=Head(D,width).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0001)
   for epoch in range(5):
    perm=idx[torch.randperm(len(idx),generator=g,device='cuda')];losses=[]
    for b in perm.split(256):
     opt.zero_grad(set_to_none=True)
     loss=torch.nn.functional.cross_entropy(m(X[b]),Y[b],weight=X.new_tensor([6.,1.],dtype=torch.float32))
     loss.backward();opt.step();losses.append(loss.detach())
    avg=float(torch.stack(losses).mean());assert math.isfinite(avg)
    summary['loss'].append(dict(part=part,D=D,epoch=epoch,loss=avg,steps=len(losses)))
    print(summary['loss'][-1],flush=True)
   path=Path('frozen')/(part+str(D)+'.pt')
   assert not path.exists()
   torch.save(m.state_dict(),path);summary['sha'][path.name]=h(path.read_bytes())
 put('results/fit.json',summary)
 print('OK',width,len(Y),summary['prior_equal'])
def choose():
 from plan import valid,path_for,signature
 freeze()
 stamp=signature('calibration')
 buf={k:[] for k in GRID}
 for j in schedule():
  assert valid(j,stamp,'calibration')
  d=read(path_for(j,'calibration'));a=d['attempt']
  assert read('ops/'+a+'/pass.json')['ok'] and int(Path('ops/'+a+'/exit.rc').read_text())==0
  buf[j['label']].append(d)
 rates={};scores=[]
 for lab,ds in buf.items():
  assert len(ds)==32
  n=sum(d['decode_n'] for d in ds);t=sum(d['decode_ns'] for d in ds)
  rr=[r for d in ds for r in d['trace']['rounds']]
  rates[lab]=n*1e9/t
  scores.append(dict(label=lab,params=GRID[lab],n=32,decode_n=n,ns=t,tps=rates[lab],avg_k=sum(r['k'] for r in rr)/len(rr),readbacks=sum(len(r['actions']) for r in rr)))
 win={}
 for name in ('dv','specpp','svip'):
  names=[k for k in GRID if k.startswith(name+'_')]
  label=min(names,key=lambda k:(-rates[k],tuple(GRID[k].values())))
  win[name]=dict(label=label,**GRID[label])
 info=read('results/fit.json')
 win['specpp']['sha']=info['sha']['all%d.pt'%win['specpp']['D']]
 v=dict(selection=win,training_signature=stamp,grid_sha=h(Path('frozen/grid.json').read_bytes()),scores=scores)
 p=Path('frozen/selected.json')
 if p.exists():assert read(p)==v
 else:put(p,v)
 print(json.dumps(win))
if __name__=='__main__':
 freeze()
 if sys.argv[1]=='fit':fit()
 if sys.argv[1]=='choose':choose()
