"""GPU1. Fit a classifier on valid observed MTP positions only; never load dev inputs."""
import random,json,hashlib,os,sys,torch,numpy as np,time,statistics,array
from pathlib import Path
from paper import Head,Predictor,update,dv_step
root=Path.cwd();src=Path(sys.argv[1]);out=Path('trained');out.mkdir(exist_ok=False)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def save(name,data):
 f=out/name
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False,default=lambda a:a.tolist())+'\n');tmp.replace(f)
assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).name)=='NVIDIA GeForce RTX 4090'
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(446)
cost=read(root/'training_price.json')
cases=read(src/'new-test.json')['prompts'];assert len(cases)==128 and all(p['role']=='train'for p in cases)
fold={u['key']:u['fold']for u in cases}
streams=[];features=[];labels=[];groups=[];audit=[];nm=0
for p in sorted(cases,key=lambda p:p['key']):
 g=p['group'];key=p['key']
 base=src/'out'/('collect-'+g)
 assert (base/'complete.json').exists() and (src/('collect-'+g+'.rc')).read_text().strip()=='0'
 rid='early:'+g+':'+key+':force15:0'
 row=read(base/'requests'/(rid+'.json'));tr=base/'rounds'/(rid+'.json')
 assert sha(tr)==row['rounds_sha256'] and row['input_sha256']==p['input_sha256'] and row['protocol']==sha(src/'frozen.sha256')
 assert hashlib.sha256(array.array('I',row['ids'])).hexdigest()==row['output_sha256']
 prev=1; count=0
 with open(base/(rid+'.bf16'),'rb')as f:
  for z in read(tr):
   assert z['k']==15 and z['graph'] and z['before']==prev and z['verify_width']==16
   assert z['positions'][0]==p['prompt_tokens']+prev-1 and z['candidates'][0]==row['ids'][prev-1]
   assert z['points']==[[z['positions'][i],z['candidates'][i+1]]for i in range(14)]
   assert z['after']-prev<=z['L']+1 and z['top'][:z['after']-prev]==row['ids'][prev:z['after']]
   f.seek(z['offset']);hidden=torch.frombuffer(bytearray(f.read(14*4096*2)),dtype=torch.bfloat16).reshape(14,4096)
   v=min(14,z['L']+1,z['after']-prev)
   y=[int(a==b)for a,b in zip(z['candidates'][1:1+v],z['top'][:v])]
   assert y==[int(t<z['L'])for t in range(v)]
   if prev==1:
    assert z['reprojected']==z['candidates'][2:5]
    audit.append(dict(key=key,fold=p['fold'],input_hash=p['input_sha256'],position=z['points'][:3],reprojected=z['reprojected'],target_top=z['top'][:3],labels=(y+[None]*3)[:3],hidden=[hashlib.sha256(u.view(torch.uint8).numpy().tobytes()).hexdigest() for u in hidden[:3]]))
   features.append(hidden);labels.extend(y+[ -1 ]*(14-v));groups.extend([fold[key]]*14)
   streams.append((g,key,z['L'],z['p1'],z['after']-prev,prev))
   prev=z['after'];count+=v;nm+=v
 assert prev==row['output_tokens']
 print('TRAIN_INPUT',key,count,flush=True)
save('offset_audit_private.json',audit)
X=torch.stack(features).cuda();del features
Y=torch.tensor(labels,device='cuda');F=torch.tensor(groups,device='cuda')
assert torch.isfinite(X).all() and (Y>=0).sum()==nm
allrows=(Y>=0).nonzero().flatten();tridx=((Y>=0)&(F!=0)).nonzero().flatten()
valid=[j for j,z in enumerate(streams) if fold[z[1]]==0]
summary=dict(train_prompts=len(cases),valid_prompts=sum(x==0 for x in fold.values()),rounds=len(streams),positions=nm,positives=int((Y==1).sum()),train_n=len(tridx),valid_n=len(allrows)-len(tridx),all_weights={},log=[],scores=[],DV=[],receipt=sha(src/'frozen.sha256'),seed=446)
def fit(D,idx,scope):
 torch.manual_seed(446)
 gen=torch.Generator(device='cuda').manual_seed(446)
 mod=Head(D).cuda()
 opt=torch.optim.AdamW(mod.parameters(),lr=.0001)
 for e in range(5):
  perm=idx[torch.randperm(len(idx),generator=gen,device='cuda')]
  loss=[]
  for b in perm.split(256):
   opt.zero_grad(set_to_none=True)
   l=torch.nn.functional.cross_entropy(mod(X.view(-1,4096)[b]),Y[b],weight=X.new_tensor([6.,1.],dtype=torch.float32))
   l.backward();opt.step();loss.append(l.detach())
  mean=float(torch.stack(loss).mean());assert np.isfinite(mean)
  summary['log'].append(dict(scope=scope,D=D,epoch=e,loss=mean,steps=len(loss)))
 name=scope+str(D)+'.pt' if scope=='fold' else 'selected.pt'
 torch.save(mod.state_dict(),out/name)
 summary['all_weights'][name]=sha(out/name)
 return mod.eval().requires_grad_(False)
def costbench(mod):
 x=X[valid[0],:1].clone()
 def cap(fn):
  s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s):
   for _ in range(8):fn()
  torch.cuda.current_stream().wait_stream(s)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):fn()
  return graph
 head=Predictor(mod,.5,x,cap)
 times=[]
 for j in range(7):
  head.acc.fill_(1);torch.cuda.synchronize()
  t=time.perf_counter()
  for i in range(128):
   head.graph.replay()
   bool(head.stop.item())
  times.append((time.perf_counter()-t)/128)
 return times
def score(mode,param,fee,probs=None):
 n=0;secs=0;ks=[];state={};nsync=0
 for ix,j in enumerate(valid):
  g,key,L,p1,a,start=streams[j];k=15;q=1.;c=cost[g]
  if mode=='dv':
   old=state.get(key,(.6,None))
   for m in range(1,15):
    z=dv_step(p1[m-1],old[0],m)
    if z>0:k=z;break
   state[key]=update(old,min(k,L),k,param)
   calls=m
  else:
   for m in range(2,15):
    q=np.float32(q*probs[ix,m-2])
    if np.float32(1)-q>param:k=m;break
   calls=m-1
  nsync+=calls;n+=min(a,k+1);ks.append(k)
  secs+=c['c'][k-1]+c['delta'][m][k]+fee*calls
 return dict(N=n,seconds=secs,rows=len(ks),rate=n/secs,mean_k=np.mean(ks),observations=nsync)
for D in (0,3):
 mod=fit(D,tridx,'fold')
 raw=[]
 # Match online single-row inference for selection.
 for x in X[valid].view(-1,4096):raw.append(mod(x[None])[0].softmax(-1)[1])
 probs=torch.stack(raw).reshape(-1,14).cpu().numpy()
 fees=costbench(mod)
 y=Y.view(-1,14)[valid].cpu().numpy();mask=y>=0
 brier=float(np.mean((probs[mask]-y[mask])**2))
 for h in [.1,.3,.5,.7,.9]:
  summary['scores'].append(dict(D=D,h=h,fees=fees,brier=brier,**score('specpp',h,statistics.median(fees),probs)))
 del mod
 save('in_progress.json',summary)
# Measured top-1 reduction and host read on full vocabulary using the deployment's graph.
from p1_kernel import current
from types import SimpleNamespace
import inspect
def dvfee():
 from types import SimpleNamespace
 x=torch.randn((15,248320),device='cuda')
 seg=SimpleNamespace(logits=x,tokens=x.argmax(-1).reshape(1,-1),values=x.new_zeros(1,15,8))
 seg.block=1024;seg.parts=(x.shape[1]+seg.block-1)//seg.block
 seg.reduction=x.new_empty(15,seg.parts,3)
 s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(s):
  for _ in range(5):current(seg,0)
 torch.cuda.current_stream().wait_stream(s)
 gr=torch.cuda.CUDAGraph()
 with torch.cuda.graph(gr):current(seg,0)
 costs=[]
 for j in range(7):
  torch.cuda.synchronize();start=time.perf_counter()
  for _ in range(128):
   gr.replay();dv_step(float(seg.values[0,0,0]),.6,1)
  costs.append((time.perf_counter()-start)/128)
 return costs
fees=dvfee()
for alpha in [.7,.8,.85,.9]:
 summary['DV'].append(dict(alpha=alpha,fees=fees,**score('dv',alpha,statistics.median(fees))))
best=max(summary['scores'],key=lambda v:(v['rate'],-v['D'],-v['h']))
alpha=max(summary['DV'],key=lambda v:(v['rate'],-v['alpha']))['alpha']
fit(best['D'],allrows,'all')
summary['selected']=dict(alpha=alpha,D=best['D'],h=best['h'],sha256=sha(out/'selected.pt'))
save('summary.json',summary)
print('TRAIN_PASS',summary['selected'],flush=True)
