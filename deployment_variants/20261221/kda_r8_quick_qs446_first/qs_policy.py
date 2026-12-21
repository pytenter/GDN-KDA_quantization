"""Per-request feedback and the single-read / per-token policies. No token lookahead."""
import hashlib,random
def seed_for(key,tag):
 return int.from_bytes(hashlib.sha256(f'446:{key}:{tag}'.encode()).digest()[:8],'big')
class Feedback:
 def __init__(self,prior,charge,epsilon,key,tag):
  assert len(prior)==len(charge)==15 and epsilon in (0.,.05)
  self.pos=[8.*x for x in prior];self.den=[8.]*15
  self.c=charge;self.eps=epsilon;self.rng=random.Random(seed_for(key,tag))
  self.pending=None
 def select(self):
  assert self.pending is None
  total=q=1.;best=-float('inf');g=1
  for i in range(15):
   q=min(q,self.pos[i]/self.den[i]);total+=q
   if total-self.c[i]>best:best=total-self.c[i];g=i+1
  explore=self.rng.random()<self.eps
  k=15 if explore else g
  self.pending=(g,k)
  return k,g,explore
 def observe(self,k,L):
  g,chosen=self.pending
  assert k==chosen and 0<=L<=k
  for j in range(1,k+1):
   w=1. if j<=g else 1./self.eps
   self.den[j-1]+=w
   if L>=j:self.pos[j-1]+=w
  self.pending=None

def capture(on,decision,data):
 on.quick=data
 for m,b in [(m,1) for m in range(1,15)]+[(2,2),(3,3)]:
  on.judges['quick',m,b]=on.seg._graph(lambda m=m,b=b:decision(on,m,b,True))
def handles(on,label):return label in on.quick['arms'] and on.quick['arms'][label]['kind']!='parent'
def bind(on,key,label,tag):
 _,_,f,band=on.bound
 model=on.bundle[f];spec=on.quick['arms'][label]
 assert key not in model['train'] and key in model['test']
 on.pl.copy_(on.pl.new_tensor(model['cal'][band]))
 c=model['prices'][band]['charge']
 on.fee.copy_(on.fee.new_tensor(c)*spec['alpha'])
 if spec['weight']!=1.:
  h=on.quick['trained'][label][f]
  for dst,n in zip(on.head[spec['m']],('mean','std','w','b'),strict=True):dst.copy_(dst.new_tensor(h[n]))
 on.feedback=Feedback(on.quick['prior'][f][band],c,spec['epsilon'],key,tag) if spec['kind']=='online' else None

def drive(on,readback):
 s=on.seg;acts=on.cur['actions'];v=on.quick['arms'][on.kind];kind=v['kind'];m=1
 if kind=='online':
  k,g,explore=on.feedback.select()
  on.cur['greedy']=g;on.cur['explore']=explore
 else:
  while m<v['m']:s.stage(m,m+1);m+=1
  prev=0
  while True:
   code=readback(on,('quick',m,m-prev));best=code>>8
   assert code==257*best and m<=best<=15
   if kind=='Strict' and best>m and m<14:
    acts.append([m,best,'CHECK',1]);prev=m
    s.stage(m,m+1);m+=1
   else:
    k=3 if kind=='probe' else best
    acts.append([m,best,'FORCE' if kind=='probe' else 'LOCK',k]);break
 while m<k:s.stage(m,m+1);m+=1
 return k
