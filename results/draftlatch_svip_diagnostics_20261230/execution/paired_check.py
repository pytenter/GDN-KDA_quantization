import os,csv,gzip,numpy as np, math
from pathlib import Path
from collections import defaultdict
root=Path(os.environ['ORR']);local=Path(os.environ['PC'])
def load(f):return list(csv.DictReader(open(f)))
u=lambda r:(r['model'],r['dataset'],r['unit'],r['turn'],r['method'])
old={u(r):r for r in load(root/'requests.csv') if r['method'] in ['linearTau11','svip-tuned']}
pc={u(r):r for r in load(local/'requests.csv') if r['method'] in ['linearTau11','svip-tuned'] and r['stage'] in ('short','long')}
assert old.keys()==pc.keys() and len(old)==1792
coh={}
for h,(src,receipts,ls) in enumerate([(root,old,['short_rounds','speed_rounds']),(local,pc,['rounds'])]):
 ix={r['job_id']:k for k,r in receipts.items()}
 for name in ls:
  with gzip.open(src/(name+'.csv.gz'),'rt') as f:
   rr=csv.reader(f);cols=next(rr); wall=cols.index('wall_ns')
   for r in rr:
    if r[0] not in ix:continue
    k=ix[r[0]];model,d,unit,turn,a=k
    n=int(r[4]);j=int(a=='svip-tuned')
    key=(model,d,old[k]['gpu'],old[k]['stratum'],unit)
    block=coh.setdefault(key,np.zeros((2,2,2,2)))
    if n==1:continue
    block[h,j,int(n==15)]+=[int(r[wall])/1e6,1]
rng=np.random.default_rng(446);output=[]
for m in ('9B','4B'):
 groups=defaultdict(list)
 for k,x in coh.items():
  if k[0]==m:
   assert np.array_equal(x[0,...,1],x[1,...,1])
   groups[k[1:-1]].append(x)
 assert sum(map(len,groups.values()))==384
 t=np.zeros((50001,2,2,2,2))
 for k in sorted(groups):
  b=np.array(groups[k]);n=len(b)
  w=rng.multinomial(n,[1/n]*n,50000)
  t[0]+=b.sum(0);t[1:]+=(w@b.reshape(n,-1)).reshape(-1,2,2,2,2)
 dv=t[...,0]/t[...,1]
 delta=dv[:,1]-dv[:,0]
 diff=delta[:,0]-delta[:,1]
 for label,y in [('k2-14',diff[:,0]),('k15',diff[:,1]),('difference',diff[:,0]-diff[:,1])]:
  lo,hi=np.quantile(y[1:],[.025,.975])
  output.append(dict(model=m,group=label,change_ms=y[0],lo95=lo,hi95=hi))
  print(m,label,'%.3f [%.3f,%.3f]'%(y[0],lo,hi))
 print('P0C vs old DL,SVIP at 2-14,15',delta[0])
with open('public/end_decision.csv','w') as f:
 w=csv.DictWriter(f, fieldnames=list(output[0]));w.writeheader();w.writerows(output)
