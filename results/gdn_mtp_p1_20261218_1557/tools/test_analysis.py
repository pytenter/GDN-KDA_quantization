"""Only algebraic CPU tests. No generated observation is exported."""
import numpy as np
from analyse import weights,choose,cvsum
def test():
 fold=np.arange(32)%4
 M=np.ones((32,15,2));M[:,4,1]=.5;M[:,6,1]=.5
 M[fold==0,2,0]=10
 w=weights(32,fold<3);ks=choose(M,fold,w)
 assert np.all(ks[:,0]==4) and np.all(w.sum(axis=1)==32)
 assert np.all(w[:,fold<3].sum(axis=1)==24)
 for j in range(20):
  for i in range(4):
   z=(w[j,:,None,None]*M)[fold!=i].sum(0)
   assert (z[:,0]/z[:,1]).argmax()==ks[j,i]
  p=sum(w[j,i]*M[i,ks[j,fold[i]]] for i in range(32))
  assert np.allclose(cvsum(M,fold,w[:20],ks[:20])[j],p)
 # Training-vs-test counterexample and stochastic k re-selection
 M[:,4,1]=M[:,6,1]=1
 M[fold!=0,2,0]=1;M[1,1,0]=30;M[2,0,0]=30
 assert len(set(choose(M,fold,w)[:,0]))>1
 print('PASS paired bootstrap, refitting, zero leakage, ties')
if __name__=='__main__':test()
