"""Small deterministic CPU controls. No dataset or GPU required."""
from features import *
from cost import oracle,oracle_ci
from learn import train,model_prob
from shared import hist
def test():
 assert hist([])==[0]*10
 assert hist([{'k':1,'L':1}])[8]==0
 assert hist([{'k':1,'L':1},{'k':3,'L':2}])[5]==1
 assert hist([{'k':1,'L':0}])[8]==1
 assert hist([{'k':3,'L':2}]*8)[9]==1
 assert groups(1)['F0']==groups(1)['F1']
 for m in (1,2):
  for f in groups(m).values():
   for k in f:
    if k not in hist_names:assert int(k[-1])<=m
 b=Boot([{'key':str(k),'group':'speed8','entropy':k%2} for k in range(16)],'8K')
 ix=np.arange(128)%16;y=np.arange(128)%3==0;p=np.arange(128)%5/5
 auc,_=b.auc(ix,y.astype(float),p)
 assert abs(auc-((p[y,None]>p[~y])+0.5*(p[y,None]==p[~y])).mean())<1e-13
 rng=np.random.default_rng(123);t=rng.uniform(8,20,(128,4));n=np.minimum((rng.integers(1,5,len(t)))[:,None],np.arange(4)+1);ks=[1,2,3]
 v=oracle_ci(n,t,ks,b,ix)
 def slow(c):
  n1=n*c[ix,None];t1=t*c[ix,None]
  k=oracle(n1,t1,ks)
  return (n1[np.arange(len(t)),k].sum()/t1[np.arange(len(t)),k].sum()/(n1[:,2].sum()/t1[:,2].sum())-1)*100
 assert np.allclose(v,ci([slow(s) for s in b.c]))
 m=train(p[:,None],y*1.)
 assert abs(model_prob(p[:,None],m).mean()-y.mean())<1e-8
 print('PASS history censoring, time ordering, probability ties, ROC, clustered oracle CI, fit')
if __name__=='__main__':test()
