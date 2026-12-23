"""Explicit M2/M1 orientation and drift sensitivity, no frequency correction."""
from windows import *
from collections import defaultdict
import json,statistics
import numpy as np
path=root/'tables'
scopes=['all','8K','32K','low','high','low_8K','low_32K','high_8K','high_32K']
drift=json.loads((path/'drift.json').read_text())
def filt(u,s):
 return s in ('all',u['context'],u['entropy'],u['entropy']+'_'+u['context'],'GPU'+u['gpu'],'GPU'+u['gpu']+'_'+u['context'])
results=[];reps=[]
for model in ('4B','9B'):
 rr=list(read(path/model/'comparisons.csv'))
 for row in rr:
  scope=row['scope'];m=row['reference'];c=drift[row['metric']]
  d=c['threshold']
  if model=='9B' or m in ('CV4','SVIP','First','A1','Fixed-4'):d=0.
  flag=d>0 and abs(math.log1p(float(row['gain_pct'])/100))<=d
  row.update(candidate='M1',drift_alert=int(flag),comparison='descriptive_only'if flag else 'paired')
  results.append(row)
  if flag and scope=='all'and row['cap']=='4096':
   reps.append(dict(model=model,reference=m,metric=row['metric'],remedy='matched M1 + '+(m if m!='CV15'else 'fixed1..15')+' on the same devices and prompts',reason='control shift may change direction'))
if reps:save(path/'retest.csv',reps)
save(path/'effects.csv',results)
assert all(round(float(next(x['gain_pct'] for x in results if x['model']=='4B' and x['cap']=='4096' and x['scope']=='all'and x['metric']=='decode'and x['reference']==m)),3)==y for m,y in [('SVIP',5.709),('CV4',15.387)])
# Complementary reciprocal check of the reverse-direction pricing experiment.
pricing=[]
for x in results:
 if x['reference']!='M2':continue
 v=x.copy()
 inv=lambda f:100*math.expm1(-math.log1p(float(x[f])/100))
 v.update(candidate='M2',reference='M1',wins=x['losses'],losses=x['wins'],gain_pct=inv('gain_pct'),lo95=inv('hi95'),hi95=inv('lo95'),delivery_ratio=1/float(x['delivery_ratio']) if x['delivery_ratio'] else '',round_ms_ratio=1/float(x['round_ms_ratio']) if x['round_ms_ratio'] else '')
 pricing.append(v)
# Recalculate the reverse interval from saved pairing weights to avoid quantile interpolation ambiguity.
raw=list(read(path/'draws.csv.gz'));K=list(P)
W=np.array([[int(x[k])for k in K]for x in raw if x['keep']=='1'])
assert W.shape==(10000,32)
W=np.r_[np.ones((1,len(K))),W]
win={(x['key'],x['method'],x['cap']):x for x in read(path/'4B/windows.csv')if x['method'] in ('linear11','linearM211')}
for z in pricing:
 parts=[]
 for g in '01':
  for b in ('8K','32K'):
   j=[i for i,k in enumerate(K) if filt(P[k],z['scope']) and P[k]['gpu']==g and P[k]['context']==b]
   if not j:continue
   col='seconds' if z['metric']=='e2e' else 'decode_seconds'
   a,c=[W[:,j]@np.array([float(win[K[i],m,z['cap']][col])for i in j]) for m in ('linear11','linearM211')]
   parts.append(np.log(a/c))
 Y=np.expm1(np.mean(parts,axis=0))*100
 assert abs(Y[0]-z['gain_pct'])<1e-8
 z['lo95'],z['hi95']=np.percentile(Y[1:],[2.5,97.5])
save(path/'pricing.csv',pricing)
raw=list(read(path/'4B/selection.csv'))
out=[]
for x in raw:
 if x['chosen']!='1' or x['baseline']!='CV4':continue
 subset=[y for y in raw if all(x[f]==y[f] for f in ('context','entropy','cap','fold'))]
 y=next(a for a in subset if a['baseline']=='CV15'and a['chosen']=='1')
 maximum=max(int(a['k'])for a in subset if a['baseline']=='CV4')
 out.append({**{k:x[k]for k in ('cap','context','entropy','fold','heldout')},'CV4':x['k'],'limit4':maximum,'hit_upper':int(int(x['k'])==maximum),'CV15':y['k'],'changed':int(x['k']!=y['k']),'beyond':int(int(y['k'])>maximum)})
assert sum(x['hit_upper']for x in out if x['cap']=='4096')==7
save(path/'fold_changes.csv',out)
print('primary & supplementary contrasts:',len(results),len(pricing),'drift sensitivity',len(reps))
