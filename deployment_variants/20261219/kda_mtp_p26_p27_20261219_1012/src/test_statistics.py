"""Pure CPU deterministic schema tests, in a throwaway tempdir only."""
import os,tempfile,csv,sys,random,shutil
from pathlib import Path
import numpy as np
d=tempfile.TemporaryDirectory();p=Path(d.name)
os.environ['RESULTS']=str(p)
from tables import *
from split_plan import plan,panel
from oracle import solve
from fork_stats import run
from explore import decide
from online_stats import pair,bootstrap
shutil.copy(Path(sys.argv[1])/'inputs.csv',p)
meta=paneldata()
q=plan(panel(Path(sys.argv[1])/'panel.csv'));assert len(q)==512
features=[];trials=[];labs=[]
for k,m in meta.items():
 for ix in (1,20):
  for i in range(1,16):
   rec=dict(key=k,cell=m['cell'],fold=m['fold'],anchor=ix,k=i,oct=1,offset=int(ix==1),strict=1,N=min(i,ix%4)+1,L=min(i,ix%4))
   labs.append(dict(rec,chain_same=1,right_censored=int(i==1)))
   features.append(dict(rec,m=i,max_probability=.3*i/15))
   for j in range(3):trials.append(dict(rec,wall_ns=100000+i*3000+j*250,switch_ns=9300,repeat=j+1))
write('strict_branches.csv',trials);write('features.csv',features);write('labels.csv',labs)
run();assert len(load('T6_bounds.csv'))==24
assert not decide()
for a in trials:
 a['wall_ns']=100000+10000*(a['k']!=8)
write('strict_branches.csv',trials)
assert len(decide())==192
print('CPU schema tests OK')
import online_stats, gzip
r=[]
with gzip.open(p/'natural_rounds.jsonl.gz','wt') as f:
 for x in q:
  v=x.copy();v.update(cell=meta[x['key']]['cell'],peak=1000,N=100,decode_n=100,decode_ns=100000000+x['seq'],total_ns=200000000+x['seq'],ttft_ns=100000000,n=101,first_n=1,L=2,proposed=3,rounds=40,measurable=1,end='stop',repeat4=0,A1_equal=1,rep_equal=1)
  r.append({k:str(d) for k,d in v.items()});f.write(json.dumps(dict(job=x['job_id'],sequence=[dict(L=2)]))+'\n')
write('natural.csv',r)
online_stats.run()
assert len(load('T4_natural.csv'))==168 and len(load('T3_pairs.csv'))==18
print('CPU natural panel checks OK')
