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
 def __init__(self,D,width):
  super().__init__()
  self.D=D
  assert D in (0,3)
  if D:self.res=nn.Linear(width,width)
  self.out=nn.Linear(width,2)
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
