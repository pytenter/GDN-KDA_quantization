"""Rerun a short, independent AR trajectory. Never read the draft, later target tokens or speculative inputs."""
import os,torch
from pathlib import Path
from runner import read,put,dest,ids
class History:
 def __init__(self):
  self.key=None;self.n=0;self.valid=False
 def install(self,model):
  self.scratch=torch.empty((4096,5,1536),dtype=torch.bfloat16,device='cuda')
  self.pos=torch.empty((4096,),dtype=torch.long,device='cuda')
  def fn(j):
   def collect(m,a,kw,out):
    h,r=out
    n=h.size(0)
    if n==0:return
    self.scratch[:n,j].copy_(h if r is None else h+r)
    if j==0:self.pos[:n].copy_(kw['positions'].reshape(-1))
    if j==4:self.n=n
   return collect
  for j,i in enumerate([4,8,12,16,22]):
   model.model.layers[i].register_forward_hook(fn(j),with_kwargs=True)
 def before(self,b):
  self.valid=len(b.reqs)==1 and b.reqs[0].rid.startswith('p2:')
  if not self.valid:return
  key=b.reqs[0].rid.split(':')[1]
  if self.key!=key:
   self.key=key;self.start=0
   self.ctx=read('private/context/'+key+'.json')
   self.end=self.ctx['starts'][1]['context']
   self.file=(Path(os.environ['QSTORE'])/self.ctx['attempt']/(key+'.bf16')).open('rb')
   self.counts=torch.zeros(5,dtype=torch.int64);self.first=None;self.maxval=0.
   self.tally={'prefill':0,'decode':0};self.steps=0
  self.n=1 if b.forward_mode.is_decode() else 0
 def after(self,b):
  if not self.valid:return
  start=self.start;stop=self.start+self.n
  assert start<stop<=self.end and self.pos[:self.n].tolist()==list(range(start,stop)),(self.key,start,stop,self.end)
  y=self.scratch[:self.n].cpu()
  x=torch.frombuffer(bytearray(self.file.read(self.n*15360)),dtype=torch.bfloat16).reshape(self.n,5,1536)
  assert x.shape==y.shape and torch.isfinite(y).all()
  neq=x!=y
  self.counts+=neq.sum((0,2))
  if neq.any():
   self.maxval=max(self.maxval,float((x.float()-y.float()).abs().max()))
   if self.first is None:
    idx=neq.nonzero()[0].tolist()
    self.first=[start+idx[0],[4,8,12,16,22][idx[1]],idx[2]]
  self.tally['decode' if b.forward_mode.is_decode() else 'prefill']+=self.n
  self.start=stop;self.steps+=1
  if self.start==self.end:
   self.file.close()
   put(dest/(self.key+'.features.json'),dict(key=self.key,rows=stop,first=self.first,max_abs=self.maxval,neq=self.counts.tolist(),n_elements=stop*7680,checkpoints=self.tally))
cap=History()
