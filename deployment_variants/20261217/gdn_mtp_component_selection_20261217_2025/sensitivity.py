from plan_selection import *
import numpy as np
sys.path.insert(0,str(root/'deployment_variants/20261216/gdn_mtp_v3_component_ablation'))
import policy as p
import csv
rows=[]; cost={}
assert p.N==2852
for g in bands:
 i=p.I(g);pr=p.choose_price(g,15,-1);pred=p.cross('F1b',15,g,False)
 cfg=config()
 cost[g]=dict(c=pr[g]['c'].tolist(),delta=pr[g]['delta'].tolist(),rho=float(pr[g]['rho']))
 for m in range(1,15):
  for name,table in [('lean',pr[g]['c']+pr[g]['delta'][m,1:]),('linear',pr[g]['linear'])]:
   assert np.allclose(cfg['live'][g][name]['total'][str(m)],pr[g]['rho']*table[m-1:],rtol=0,atol=1e-10)
 for method in ['risk','c4no','c4']:
  q=p.Rule('S3' if method=='c4' else 'S10',feat='F1b',cost='C4')
  curves=[]
  for t in np.arange(.1,.91,.1):
   if method=='risk':
    moves=np.zeros((len(i),16),int)
    for m in range(1,15):moves[:,m]=np.where(1.-pred[:,m-1,m-1].astype(float)>t,m,-1)
   else:moves=p.policy(q,pr,i,pred,{},th=t)
   run=p.ledger(q,pr,i,moves)
   curves.append(dict(group=g,method=method,threshold=t,count=len(i),T=float(run['t'].sum()),N=int(run['n'].sum()),train_tps=p.rate(run['n'],run['t']),avg_k=run['k'].mean(),main_threshold=cfg['bounds'][g]['risk' if method=='risk' else 'C4']))
  w=max(curves,key=lambda x:x['train_tps'])
  for v in curves:v.update(best=int(v is w))
  print(g,method,w['threshold'],w['main_threshold'],round(w['train_tps'],3))
  rows+=curves
p.csvout(A/'OOF_thresholds.csv',rows)
save(A/'training_price.json',cost)
