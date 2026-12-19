from tables import *
def decide():
 s=load('strict_branches.csv');panel=paneldata();queue=[];audit=[]
 for length in ['8K','32K']:
  data=[x for x in s if x['cell'].startswith(length+'-') and int(x['oct'])]
  if not data:
   audit.append(dict(length=length,reason='no strict observation'));continue
  scores={k:sum(int(x['N']) for x in v)*1e9/sum(int(x['wall_ns']) for x in v) for k,v in by(data,lambda x:int(x['k'])).items()}
  assert set(scores)==set(range(1,16))
  lo=max(range(1,6),key=scores.get);hi=max(range(6,16),key=scores.get)
  trigger=scores[hi]>=0.99*scores[lo]
  audit.append(dict(length=length,shallow=lo,deep=hi,ratio=scores[hi]/scores[lo],trigger=trigger,scores=scores))
  if not trigger:continue
  q=[k for k,v in panel.items() if v['cell'].startswith(length+'-')];assert len(q)==16
  pre=[(k,0) for k in q]+[(v,k) for j,v in enumerate(q) for k in ([lo,hi] if not j%2 else [hi,lo])]
  for j,(key,k) in enumerate(pre+pre[::-1]):
   rep=j//48+1;arm='A1' if not k else f'B{k:02d}'
   queue.append(dict(seq=len(queue),job_id=f'explore-{key}-{arm}-r{rep}',key=key,fold=panel[key]['fold'],block='B' if k else 'A1',route='new' if k else 'ar',arm=arm,method=arm,k=k,repeat=rep))
 write('extra_plan.csv',queue);write('trigger.csv',audit)
 return queue
