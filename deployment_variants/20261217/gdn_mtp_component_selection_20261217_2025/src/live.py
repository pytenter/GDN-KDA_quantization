"""GPU decisions. The p1 path has no gain/entropy/sort head or extra scalar read."""
import torch
from predict3 import apply,bind,survival,features
class Live:
 def __init__(self,cfg,g,kind,m,buf,ctx):
  self.m=m;self.x=buf;self.mode=kind
  if kind=='topgate' or kind.startswith('svip-'):
   self.bound=cfg['bounds'][g][kind];return
  self.tau=cfg['bounds'][g]['C4' if kind.startswith('c4') else 'risk']
  self.q=cfg['live'][g][kind];self.f=self.q['feature']
  self.first=bind(self.q['heads'][str(m)],buf.device)
  self.cost=buf.new_tensor(self.q['total'][str(m)])
  self.steps=[j for j in self.q['steps'] if m+j<15]
  if self.steps:
   self.second=bind(self.q['net'][str(m)],buf.device)
   self.options=torch.tensor([-b for b in self.steps],device=buf.device)
 def value(self):
  m=self.m;s=self.x[:,:m]
  if self.mode=='topgate':return torch.where(s[0,-1,0]<self.bound,m,-1 if m<14 else 15)
  if self.mode.startswith('svip-'):
   target={'svip-plus':m+1,'svip-min2':max(2,m),'svip-min3':max(3,m)}.get(self.mode,m)
   return torch.where(s[0,-1,4]>self.bound,target,-1 if m<14 else 15)
  if self.f=='F0':x=s[:,-1:,0]
  elif self.f=='F1b':x=s[:,:,0]
  elif self.f=='F2':
   p,e,v=s[:,:,0],s[:,:,4],s[:,:,3].clamp(0,40);a=p.mean(1)
   x=torch.stack([s[:,:,6].clamp(-30,0).sum(1),p.amin(1),a,e.amax(1),e.mean(1),v.amin(1),p[:,-1]-(p[:,:-1].mean(1) if m>1 else a),((p-a[:,None])**2).mean(1),(p.flip(1)>.9).float().cumprod(1).sum(1),a*0+m],1)
  else:
   assert self.f=='F12'
   x=features(s,None,self.f,None)
  p=survival(apply(self.first,x),'logit')
  if self.mode=='risk':return torch.where(1-p[0,m-1]>self.tau,m,-1 if m<14 else 15)
  if self.mode in ('c4','c4no'):
   k=(p[0]>=self.tau).sum().clamp(m,15)
   return k if m==14 else torch.where(k<=m+int(self.mode=='c4'),k,-1)
  vals=1+p.cumsum(1)[:,m-1:]-self.cost
  best,idx=vals.max(1);k=idx[0]+m
  if self.mode in ('noadd','linno') and m<14:return torch.where(k==m,k,-1)
  from actions import switch,act
  flags=switch(self.mode)
  if flags is not None:return act(m,k,flags)
  if not self.steps:
   nxt=next((j for j in self.q['schedule'] if j>m),15)
   return k if nxt==15 else torch.where(k<=nxt,k,m-nxt)
  from decide3 import design
  t=p.clamp(1e-6,1-1e-6)
  h=-(t*t.log()+(1-t)*(1-t).log()).mean(1)
  z=vals.topk(2,dim=1).values
  scores=apply(self.second,design(p,m,best,h,z[:,0]-z[:,1]))[0]
  v,j=scores.max(0)
  return torch.where(v>0,self.options.index_select(0,j.reshape(1))[0],k)
