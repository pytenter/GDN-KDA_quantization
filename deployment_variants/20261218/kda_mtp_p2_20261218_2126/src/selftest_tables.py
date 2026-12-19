"""Temporary, deterministic unit inputs, never saved with GPU observations."""
import os,tempfile
from pathlib import Path
import numpy as np
def test(directory):
 os.environ['RESULTS']=directory
 from tables import write,load
 import online_stats,fork_stats,cost
 rng=np.random.default_rng(731)
 natural=[];raw=[];profiles=[];label=[];signal=[]
 for cell in ('8K-low','8K-high','32K-low','32K-high'):
  for idx in range(8):
   key=cell+str(idx)
   for rep in (1,2):
    for m in ['A0','A1','N3']+['B%02d'%i for i in range(1,16)]:
     n=40+idx;v=10000000*rng.integers(1,11)
     natural.append(dict(key=key,cell=cell,fold=idx//2,method=m,first_n=1,n=n,decode_n=n-1,decode_ns=v,total_ns=v+4000000,ttft_ns=4000000,measurable=1,L=1,N=2,proposed=3,rounds=20,repeat4=0,end='length',peak=23400000,A1_equal=1,A0_equal=1,rep_equal=1))
   for a in (1,64):
    u=rng.integers(0,16)
    for k in range(1,16):
     n=min(k,u)+1;x=dict(key=key,cell=cell,anchor=a,fold=idx//2,k=k,N=n,L=n-1,context=10000,strict=1,aligned=1)
     for r in range(1,4):
      t=7000000+100000*k+rng.integers(100000)
      row=dict(x,repeat=r,wall_ns=t,switch_ns=20,restore_ns=1000)
      raw.append(row)
      profiles.append(dict(row,whole_ms=8,target_ms=t/1.e6-1,proposal_ms=.5,accept_ms=.1,commit_ms=.1,extend_ms=.3))
     label.append(dict(x,chain_same=1,observed=min(k,n)))
     signal.append(dict(key=key,cell=cell,anchor=a,m=k,chosen=.9))
 for name,rows in [('natural',natural),('all_branches',raw),('strict_branches',raw),('profiles',profiles),('features',signal),('labels',label)]:write(name+'.csv',rows)
 online_stats.run();cost.run();fork_stats.bounds(raw,raw);fork_stats.marginal(raw);fork_stats.survival()
 import plot
 plot.draw()
 print('CPU table selftest',[(n,len(load(n+'.csv'))) for n in ['T2','T3','T4_curve','T5','T6_chain']])
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:test(d)
