"""Ratio-of-sums objective. Times in nanoseconds, whole prompts stay together."""
import numpy as np
from collections import defaultdict
import itertools,math
def solve(n,t,actions='round',key=None):
 n=np.asarray(n,np.float64);t=np.asarray(t,np.float64)/1e9
 assert n.shape==t.shape and n.ndim==2 and np.isfinite(t).all() and (t>0).all() and (n>0).all()
 if actions=='round':ix=np.arange(len(n))
 elif actions=='prompt':
  assert key is not None and len(key)==len(n)
  ix=np.unique(key,return_inverse=True)[1]
 else:ix=np.zeros(len(n),dtype=int)
 gn=np.zeros((ix.max()+1,n.shape[1]));gt=np.zeros_like(gn)
 np.add.at(gn,ix,n);np.add.at(gt,ix,t)
 j=np.arange(len(gn));old=-1.;rho=0.
 for _ in range(128):
  scores=gn-rho*gt
  pick=np.argmax(scores>=scores.max(1,keepdims=True)-1e-11,1)
  if isinstance(actions,int):pick[:]=actions-1
  nn=gn[j,pick].sum();tt=gt[j,pick].sum()
  new=nn/tt
  if math.isclose(new,rho,rel_tol=1.e-13,abs_tol=1.e-13):return new,pick[ix]+1
  assert new>=rho-1e-8
  old,rho=rho,new
 raise ArithmeticError('Dinkelbach did not converge')
def panel(n,t,key):
 assert n.ndim==3 and n.shape[2]==3 and n.shape[1]==15
 assert (n==n[:,:,:1]).all()
 out={}
 for strategy in (3,'fixed','prompt','round'):
  rho,k=solve(n.sum(2),t.sum(2),strategy,key)
  med,_=solve(n[:,:,0],np.median(t,2),strategy,key)
  N=T=0
  for i in range(3):
   _,held=solve(n.sum(2)-n[:,:,i],t.sum(2)-t[:,:,i],strategy,key)
   N+=n[np.arange(len(n)),held-1,i].sum();T+=t[np.arange(len(n)),held-1,i].sum()
  out[strategy]=(rho,k,med,N*1.e9/T)
 assert np.min(np.diff([v[0] for v in out.values()]))>=-1e-7
 return out
def selftest():
 rng=np.random.default_rng(20261218)
 for _ in range(80):
  n=rng.integers(1,8,(4,4));t=rng.integers(800000,14000000,n.shape)
  keys=[2,2,7,7]
  for s in ('fixed','prompt','round'):
   r,k=solve(n,t,s,keys);best=0
   for v in itertools.product(range(4),repeat=4):
    if s=='fixed' and len(set(v))>1:continue
    if s=='prompt' and (v[0]!=v[1] or v[2]!=v[3]):continue
    best=max(best,n[np.arange(4),v].sum()*1.e9/t[np.arange(4),v].sum())
   assert np.isclose(r,best,rtol=1.e-12)
 a=np.ones((8,15,3));p=panel(a,a*1e9,np.arange(8)//2)
 assert (p['round'][1]==1).all() and p[3][0]==1
 print('PASS: 240 exhaustive comparisons and tie-break/held-clock tests')
if __name__=='__main__':selftest()
