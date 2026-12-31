"""Decompose matched historical timing and descriptive new device projection using supplied tables."""
import csv,sys,statistics,json,math,collections
from pathlib import Path as P
base=P(sys.argv[1]);out=P(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(n):return list(csv.DictReader((base/(n+'.csv')).open()))
def single(v,**filters):
 subset=[x for x in v if all(x[k]==w for k,w in filters.items())]
 assert len(subset)==1,(filters,len(subset))
 return subset[0]
def write(n,x):
 with (out/(n+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(x[0]));w.writeheader();w.writerows(x)
macro=read('macro');work=read('workloads');dec=read('decomposition');traj=read('trajectory')
log=read('ar_log')
D=['MT','GSM','HE','8K','32K'];models=['9B','4B'];effects=[];paths=[];cc=[]
def price(m,b,a):return single(macro,model=m,batch=b,method=a)
def ratio(x,y,k):return float(x[k])/float(y[k])
def gr(m,b,a):return ratio(price(m,b,'DL'),price(m,b,a),'tps')
g=lambda r:100*(r-1)
def verify(x,y,tol=.00001):assert abs(x-y)<tol,(x,y)
for m in models:
 for a,b,c in [('Static','SHabl','DLabl'),('Step','SHabl','DLabl'),('SVIP','SH','PC'),('SVIP','PC','DL'),('SVIP','SH','DL')]:
  a0,a1=price(m,b,'DL'),price(m,c,'DL')
  b0,b1=price(m,b,a),price(m,c,a)
  u,v=ratio(a0,b0,'N'),ratio(a1,b1,'N');p,q=ratio(a0,b0,'ms'),ratio(a1,b1,'ms')
  n=50*(v-u)*(1/p+1/q);t=50*(u+v)*(1/q-1/p)
  z=single(dec,model=m,start=b,end=c,ref=a)
  for k,x in [('old_gain',g(u/p)),('new_gain',g(v/q)),('N_contribution_pp',n),('time_contribution_pp',t)]:verify(float(z[k]),x)
  verify(t+n,g(v/q)-g(u/p))
  effects.append(dict(model=m,baseline=a,original=b,comparison=c,original_gain=g(u/p),new_gain=g(v/q),delivery_pp=n,wall_pp=t,DL_tps_change=g(ratio(a1,a0,'tps')),baseline_tps_change=g(ratio(b1,b0,'tps')),relative_cost_old=g(p),relative_cost_new=g(q),delivery_old=g(u),delivery_new=g(v),remaining_ms_when_ref_fixed=float(a1['ms'])*(1-v/q/(u/p))))
 for a in ('DL','SVIP','Fixed'):
  for k in ('all','1','2-14','15'):
   if a=='DL'and k=='1' or a=='Fixed'and k not in ('all','2-14'):continue
   x,y=(single(traj,model=m,batch=b,arm=a,k=k)for b in ('SH','PC'))
   assert x['matched_n']==y['matched_n']==x['full_n']==y['full_n']
   paths.append(dict(model=m,method=a,k=k,n=x['matched_n'],SH_ms=x['wall_ms'],PC_ms=y['wall_ms'],diff_ms=float(y['wall_ms'])-float(x['wall_ms']),cpu_wait_change_ms=float(y['host_wait_ms'])-float(x['host_wait_ms']),switch_change_us=(float(y['switch_ms'])-float(x['switch_ms']))*1000))
 for b in ('SH','PC','DL'):
  for a in ('SVIP','Fixed','AR'):
   cc.append(dict(model=m,batch=b,reference=a,ratio=gr(m,b,a),delta_pct=g(gr(m,b,a))))
 for x in [v for v in log if v['model']==m]:
  verify(math.log(float(x['new_x'])/float(x['old_x'])),float(x['log_delta']))
 v=single(read('prior/historical_gap'),model=m);verify(sum(float(n)for k,n in v.items()if k.startswith(('svip-tuned','linearTau11'))),float(v['change_pp']))
 for r in [u for u in read('prior/same_trajectory')if u['model']==m]:
  verify(float(r['dl_delta_ms'])-float(r['svip_delta_ms']),float(r['gap_delta_ms']))
 for b in ['SHabl','DLabl','SH','PC','DL']:
  for a in (['Step','Static'] if b.endswith('abl')else ['SVIP','Fixed']):
   for d in D:
    x,y=(single(work,model=m,batch=b,task=d,method=t)for t in ['DL',a])
    verify(ratio(x,y,'N')/ratio(x,y,'ms'),ratio(x,y,'tps'))
write('archive_effects',effects);write('archive_path',paths);write('archive_gains',cc)
print('verified history, interactions and units')
