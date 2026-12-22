"""Descriptive tails and influence checks. No deletions, replacement or recosting."""
from windows import *
import numpy as np
import statistics
t=root/'tables/4B'
r=root/'data/4B'
obs={(x['key'],x['method']):x for x in read(r/'requests.csv')}
q=[];tails=[]
for rid,gg in itertools.groupby(read(r/'rounds.csv.gz'),lambda x:(x['key'],x['method'])):
 x=obs[rid];a=list(gg)
 wall=np.array([int(y['wall_ns']) for y in a])*1e-6
 fwd=np.array([int(y['forward_wall_ns'])for y in a])*1e-6
 K=np.array([int(y['k']) for y in a])
 if not len(wall):continue
 tags={k:x[k]for k in ('gpu','card_sequence','key','entropy','context','method','output_tokens')}
 q.append(dict(**tags,rounds=len(wall),p50_ms=np.median(wall),p95_ms=np.percentile(wall,95),p99_ms=np.percentile(wall,99),max_ms=wall.max(),max_at=int(wall.argmax())+1,max_forward_ms=fwd[wall.argmax()],ge100ms=int((wall>=100).sum()),ge100ms_full_duration_ms=wall[wall>=100].sum(),graph_width_min=K.min()+1,graph_width_max=K.max()+1))
 for j in np.flatnonzero(wall>=100):
  tails.append(dict(**tags,round_1based=j+1,wall_ms=wall[j],forward_wall_ms=fwd[j],k=K[j],L=a[j]['L'],N=a[j]['N'],sync_ms=int(a[j]['sync_ns'])*1e-6))
save(t/'round_tails.csv',q)
if tails:save(t/'rounds_ge100ms.csv',tails)
x={p['key']:p for p in read(t/'paired.csv') if p['reference']=='SVIP'and p['cap']=='4096'}
inf=[]
for k in P:
 def gain(ex=None):
  ratios=[]
  for ctx in ('8K','32K'):
   for d in ('0','1'):
    g=[p for p in P if P[p]['gpu']==d and P[p]['context']==ctx and p!=ex]
    a,b=[sum(float(obs[p,m]['decode_seconds']) for p in g) for m in ('linear11','svip-tuned')]
    ratios.append(b/a)
  return (math.prod(ratios)**.25-1)*100
 inf.append(dict(key=k,context=P[k]['context'],gpu=P[k]['gpu'],entropy=P[k]['entropy'],gain_all_pct=gain(),diagnostic_leave_one_out_pct=gain(k),change_pp=gain(k)-gain(),M1_saved_ms=-float(x[k]['decode_delta_ms'])))
save(t/'influence.csv',inf)
print('Tail audit',len(q),len(tails),'LOO range',min(v['diagnostic_leave_one_out_pct']for v in inf),max(v['diagnostic_leave_one_out_pct']for v in inf))
