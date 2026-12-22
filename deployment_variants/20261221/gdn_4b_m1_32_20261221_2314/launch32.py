import sys,csv,os,json,time,subprocess,fcntl
from pathlib import Path
sys.path.insert(0,'plan')
import check_plan as cp
from jobs4 import go,rd,dump,Q,sha
jobs=cp.read_csv(cp.JOBS)
assert jobs==[{k:str(v)for k,v in u.items()} for u in cp.plan()]
assert rd('fingerprint4.json')['revision']==Path('ops/weight.ok').read_text()
assert len(Q)==34 and len(rd('shard_check.json'))==28 and all(not v['new_nonfinite'] and v['finite_unchanged'] for v in rd('shard_check.json'))
def names(i,mode):
 if mode in ('prear','presp'):
  key=['v3-speed8-109','he-speed32-28'][i]
  return [(key,m)for m in (['ar']if mode=='prear' else ['fixed'+str(k)for k in (1,2,3,4,5,6,7,15)]+['linear11','svip-tuned'])]
 a=[v for v in jobs if int(v['gpu'])==i and v['block']==('ar'if mode=='ar32'else 'spec')]
 assert len(a)==(16 if mode=='ar32'else 96)
 return [(v['key'],v['method'])for v in a]
def call(i,mode):
 j=names(i,mode)
 assert all(Q[x]['gpu']==i for x,m in j)
 go(mode,i,dict(prear='ar',presp='p1check',ar32='ar',test32='m1formal')[mode],96 if mode.startswith('pre') else 4096,j)
def qual(i):
 for mode in ['prear','presp']:call(i,mode)
if __name__=='__main__':
 i=int(sys.argv[1]);f=open(f'ops/launch{i}.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);qual(i)

