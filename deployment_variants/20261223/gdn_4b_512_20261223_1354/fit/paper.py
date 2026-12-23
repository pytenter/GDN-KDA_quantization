"""Decision adapters only. The target and native MTP are always frozen."""
import torch
from torch import nn
import hashlib
def update(state,L,k,alpha):
 gamma,r=state
 assert 0<=L<=k<=15 and k>=1
 r=L/k if r is None else 0.5*r+0.5*L/k
 trial=gamma+(.01 if r<=alpha else -.01)
 return (.9*gamma+.1*trial,r)
def dv_step(p,gamma,m):
 return m if p<gamma else 15 if m==14 else -1
class Head(nn.Module):
 def __init__(self,D):
  super().__init__()
  self.D=D
  assert D in (0,3)
  if D:self.res=nn.Linear(2560,2560)
  self.out=nn.Linear(2560,2)
 def forward(self,x):
  x=x.float()
  for _ in range(self.D):x=x+nn.functional.silu(self.res(x))
  return self.out(x)
class Predictor:
 def __init__(self,model,h,carry,graph):
  self.model=model
  self.h=h
  self.acc=torch.ones((),device=carry.device,dtype=torch.float32)
  self.prob=self.acc.clone()
  self.stop=self.acc.bool()
  def predict():
   self.prob.copy_(model(carry).softmax(-1)[0,1])
   self.acc.mul_(self.prob)
   self.stop.copy_((1-self.acc)>h)
  self.graph=graph(predict)
  self.acc.fill_(1)
 @classmethod
 def load(cls,conf,segment,root):
  f=root/'selected.pt'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==conf['sha256']
  mod=Head(conf['D'])
  mod.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
  mod.cuda().eval().requires_grad_(False)
  return cls(mod,conf['h'],segment.carry,segment._graph)
