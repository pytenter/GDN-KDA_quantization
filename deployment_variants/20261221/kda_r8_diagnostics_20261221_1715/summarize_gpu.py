"""Separate paired uninstrumented deltas from event attribution. Units microseconds."""
import csv,statistics as st,sys
from pathlib import Path
from collections import defaultdict,Counter
from summarize7 import read,save
def median(v):return st.median(v)
def aggregate(p):
 results=[]
 for name in ['timing','probe','frozen','placeholder']:
  data=read(p/(name+'.csv'));grp=defaultdict(list)
  for r in data:
   if int(r['b'])==0:continue
   k=tuple(r[key] for key in ['key','band','m','b','suffix'])
   grp[k].append(r)
  assert len(grp)==31*25*(1+(name in ('timing','probe')))
  points=[]
  for (key,band,m,b,suffix),vals in grp.items():
   assert sorted(v['rep'] for v in vals)==['1','2','3']
   row=dict(key=key,band=band,m=m,b=b,suffix=suffix)
   for v in vals:assert int(v['k'])==int(m)+int(b)+int(suffix)
   row['wall_delta_us']=median((int(z['on'])-int(z['off']))*.001 for z in vals)
   if name=='probe':
    for k in [field[3:] for field in vals[0] if field.startswith('on_') and field.endswith('_us')]:
     row[k]=median(float(z['on_'+k])-float(z['off_'+k]) for z in vals)
     if k=='gpu_draft_span_us':
      row['draft_off_us']=median(float(z['off_'+k]) for z in vals)
      row['draft_on_us']=median(float(z['on_'+k]) for z in vals)
   points.append(row)
  save(p/(name+'_cells.csv'),points)
  for band,b,suffix in sorted({(v['band'],v['b'],v['suffix']) for v in points}):
   xs=[v for v in points if (v['band'],v['b'],v['suffix'])==(band,b,suffix)]
   keys=sorted({x['key'] for x in xs})
   def series(k):return [median(x[k] for x in xs if x['key']==q) for q in keys]
   timing=series('wall_delta_us');lo,_,hi=st.quantiles(timing,n=4,method='inclusive')
   obj=dict(stage=name,band=band,b=b,suffix=suffix,prompts=len(keys),pairs=len(xs)*3,delta_us=median(timing),q25_us=lo,q75_us=hi)
   for k in ['gpu_judge_us','cpu_wait_us','cpu_submit_extra_us','cpu_common_draft_submit_us','cpu_post_to_verify_us','gpu_draft_span_us','gpu_extra_span_us','gpu_copy_span_us','gpu_hostgap_us','gpu_suffix_us','gpu_gap_before_target_us','gpu_target_graph_us','gpu_through_post_us','gpu_total_span_us','draft_off_us','draft_on_us']:
    obj[k]=median(series(k)) if k in xs[0] else ''
   results.append(obj)
 save(p/'pulse.csv',results)
if __name__=='__main__':aggregate(Path(sys.argv[1]))
