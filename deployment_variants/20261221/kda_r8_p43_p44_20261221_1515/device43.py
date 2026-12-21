"""Causal decision graphs. One pinned word per actual decision, no shadow validation."""
import torch,os
from lib4 import D,read,sha,put,sig
from runner import dest
from p1_kernel import current
from reference import STEPS,decode,choose_action
from kda_r8_one_read import write_depth,SHA
def encode(values,g,mask,m,buf):
 best=values.argmax()+m
 if g is None:op=best
 else:
  gain,index=torch.where(mask,g,-torch.inf).max(0)
  op=torch.where(gain>0,index+16,best)
 buf.copy_(best*256+op)
def decision(on,m,stride,first=False):
 s=on.seg
 for r in range(m-stride,m):current(s,r)
 mu,sd,w,b=on.head[m]
 x=s.values[:,:m,0]
 raw=torch.addmm(b,((x-mu)/sd).clamp(-12,12),w).sigmoid().cummin(1).values[0]
 a,d=on.pl[m-1].unbind(0)
 p=raw.clamp(1e-5,1-1e-5)
 q=torch.where((a==1)&(d==0),raw,(a*(p/(1-p)).log()+d).sigmoid()).cummin(0).values
 val=(1+q.cumsum(0)-on.fee)[m-1:]
 if first:return encode(val,None,None,m,on.word)
 top=val.topk(2).values
 q0=q.clamp(1e-6,1-1e-6)
 h=-(q0*q0.log()+(1-q0)*(1-q0).log()).sum()/15.0
 v=q[m-1:m+1]
 f=torch.cat([q,q.square(),top[:1],h.reshape(1),top[:1]-top[1:],v*(1-v)])
 mu,sd,w,b=on.weights[m-1]
 g=torch.addmm(b,((f-mu)/sd).clamp(-12,12)[None,:],w)[0]
 encode(val,g,on.mask[m-1],m,on.word)
def q23(on):
 s=on.seg
 current(s,0);current(s,1)
 write_depth(s.values,on.head,on.price,on.word)
def unit(on):
 count=0;buf=on.word
 for m in range(1,15):
  for k in range(m,16):
   v=[float(i==k) for i in range(m,16)]
   for arm in STEPS:
    for scores in [(1.,1.),(-1.,0.),(.5,1.)]:
     mask=torch.tensor([m+b<15 and b in STEPS[arm] for b in (1,2)],device=buf.device)
     encode(on.price.new_tensor(v),on.price.new_tensor(scores),mask,m,buf)
     action=decode(int(buf),m)
     assert action==[m,k,*choose_action(arm,m,v,{1:scores[0],2:scores[1]})]
     count+=1
 return count
def init(on,states):
 s=on.seg;z=s.values.new_zeros
 on.word=torch.zeros((),device=s.values.device,dtype=torch.int32)
 on.host=torch.empty_like(on.word,device='cpu',pin_memory=True)
 on.view=on.host.numpy();on.fence=torch.cuda.Event()
 on.fence.record()
 on.pl=z((14,2,15));on.pl[:,0].fill_(1)
 on.fee=z(15);on.fee.copy_(on.price)
 on.weights=[[z(35),z(35).fill_(1),z((35,2)),z(2)] for _ in range(14)]
 on.mask=torch.zeros((14,2),device=s.values.device,dtype=torch.bool)
 on.kind=None;on.charges=None;on.bundle=None;on.fingerprint=None
 if os.environ['P4_STAGE'] not in ('price','cal'):
  p=D/'bundle/models.json'
  on.fingerprint=sha(p)
  assert on.fingerprint==read(D/'bundle/ready.json')['sha']
  on.bundle=read(p)
 count=unit(on)
 on.word.zero_()
 on.judges={(m,b):s._graph(lambda:decision(on,m,b)) for m in range(1,15) for b in (1,2) if b==1 or m>=3}
 on.judges['A']=s._graph(lambda:decision(on,1,1,True))
 on.judges['Q23']=s._graph(lambda:q23(on))
 graphs=set()
 def install(backend):
  original=backend.replay
  def guard(*args,**kw):
   if on.cur:
    w=on.worker.target_worker.model_runner.decode_cuda_graph_runner.raw_num_token
    assert 'target_launch' not in on.cur and w==on.cur['k']+1
    on.cur['target_launch']=w
   return original(*args,**kw)
  backend.replay=guard
 for st in states.values():
  backend=st.target_graph_runner.backend
  if id(backend) not in graphs:install(backend);graphs.add(id(backend))
 put(dest/'gate43.json',dict(model=SHA,package=on.fingerprint,units=count,pinned=on.host.is_pinned(),graphs=len(on.judges),backends=len(graphs)))
def bind(on,key,label):
 on.kind=label;on.choose(key,'C3')
 if label not in STEPS:return
 mask=[[b in STEPS[label] and m+b<15 for b in (1,2)] for m in range(1,15)]
 on.mask.copy_(torch.tensor(mask,dtype=torch.bool,device=on.mask.device))
 if on.bundle is None:
  assert label=='D'
  on.fee.copy_(on.price)
  return
 _,_,fold,band=on.bound;model=on.bundle[fold]
 assert key not in model['train'] and key in model['test'] and model['base']==sig(on.models[fold]['heads'])
 on.pl.copy_(on.pl.new_tensor(model['cal'][band]))
 on.fee.copy_(on.fee.new_tensor(model['prices'][band]['charge']))
 if label!='A':
  for row,params in zip(on.weights,model['d2'][label],strict=True):
   for dst,src in zip(row,params,strict=True):dst.copy_(dst.new_tensor(src))
def readback(on,key):
 on.judges[key].replay()
 on.host.copy_(on.word,non_blocking=True)
 on.fence.record()
 on.fence.synchronize()
 return int(on.view[()])
def drive(on):
 s=on.seg;acts=on.cur['actions'];m=1
 # Forced paths are isolated from all policy trajectories.
 if on.charges is not None:
  prev=0
  for t in on.charges:
   while m<t:s.stage(m,m+1);m+=1
   acts.append(decode(readback(on,(t,t-prev)),t));prev=t
  k=on.preset
  assert k>=m
 elif on.kind=='Q23':
  s.stage(1,2);m=2
  k=readback(on,'Q23')
  assert k in (2,3),('Q23',on.bound,k)
  acts.append([2,k,'LOCK',k])
 else:
  prev=0
  while True:
   w=readback(on,'A' if on.kind=='A' else (m,m-prev))
   a=decode(w,m);acts.append(a)
   if a[2]=='LOCK':k=a[3];break
   assert a[3] in STEPS[on.kind]
   prev=m
   for _ in range(a[3]):s.stage(m,m+1);m+=1
 while m<k:s.stage(m,m+1);m+=1
 return k

