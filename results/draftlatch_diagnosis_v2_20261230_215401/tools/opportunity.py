"""Account for critical gaps without adding overlapped CPU/GPU durations."""
import csv,gzip,statistics,math,json,sys,collections
from pathlib import Path as P
from statistics import mean,median
data,out=map(P,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
def write(n,x):
 with (out/(n+'.csv')).open('w',newline='')as h:
  w=csv.DictWriter(h,list(x[0]));w.writeheader();w.writerows(x)
def group(q,key):
 d=collections.defaultdict(list)
 for x in q:d[key(x)].append(x)
 return d
def total(q,key):return sum(v[key]for v in q)
def avg(q,k):return total(q,k)/len(q)
def dist(x):return median(x)if x else ''
def fmt(x,y):return 1000*x/y if y else ''
records=[];pairs=[];coh=[];rate=[]
for z in map(json.loads,gzip.open(data/'time.jsonl.gz','rt')):
 a=z['arm'];k=z['k']
 if a not in ('A','SVIP','Step'):continue
 labels=collections.defaultdict(list)
 for label,x,y,t,s in z['times']:labels[label].append((x,y,t,s))
 def events(s):return [x[2]for x in labels[s]]
 p=events('predict-');draft=events('draft_segment+');n=len(draft)
 assert len(p)==len(z['reads'])==len(events('feature+')) and n==k-1
 assert len(p)==(min(13,k-1) if a=='A' else min(k,14))
 count=min(n,len(p));ret=[v[1]for v in z['reads']]
 gaps=[draft[j]-p[j]for j in range(count)]
 remains=[ret[j]-p[j] for j in range(count)]
 assert min(gaps+[0])>-.1
 mt=sum(x-y for x,y in zip(events('draft_segment-'),draft))
 # Device intervals from feature submission to decision; may include launch gaps.
 fg=events('feature+')
 ctrl=sum(u-v for u,v in zip(p,fg))
 last=events('target_verify_graph+')[0]-(events('draft_segment-')[-1] if n else events('seed-')[0])
 first=z['reads'][0];inherited=max(0,min(first[1],events('forward+')[0])-first[0])
 t=events('target_verify_graph-')[0]-events('target_verify_graph+')[0]
 de=events('draft_extend_graph-')[0]-events('draft_extend_graph+')[0]
 ac=events('target_verify-')[0]-events('target_verify_graph-')[0]
 lst_included=1 if a!='A' and k<15 else 0
 # The sum opportunity of continuation edges excludes the final read from stopping comparators.
 records.append(dict(model=z['model'],id=z['id'],task=z['task'],index=z['index'],arm=a,k=k,N=z['N'],n=n,read=len(p),early_edges=count,decision_to_mtp=sum(gaps),until_cpu_return=sum(remains),return_to_next=sum(gaps)-sum(remains),all_device_ctrl=ctrl,tailgap=last,final_observation=lst_included,prior_work=inherited,total_wait=sum(y-x for x,y in z['reads']),mtp=mt,verify=t,ext=de,commit=ac))
for scope in ['all','task','bin']:
 def level(z):return 'all'if scope=='all'else z['task'] if scope=='task' else '1' if z['k']==1 else '2-14' if z['k']<15 else '15'
 for (m,d,a),q in group(records,lambda x:(x['model'],level(x),x['arm'])).items():
  l=len(q);n=total(q,'N');e=total(q,'early_edges')
  base=dict(scope=scope,model=m,unit=d,arm=a,rounds=l,delivered=n,continuations=e,wait_inherited_pct=100*total(q,'prior_work')/total(q,'total_wait'),us_continuation=total(q,'decision_to_mtp')/e if e else '',us_since_GPU_until_return=total(q,'until_cpu_return')/e if e else '')
  for k in ['decision_to_mtp','until_cpu_return','return_to_next','all_device_ctrl','tailgap','mtp','verify','commit','ext']:
   base[k+'_us_per_round']=avg(q,k);base[k+'_ms_per_1k']=total(q,k)/n
  rate.append(base)
write('continuations',rate)
# Identical self-generated prefix anchor positions; same word chosen by AR is guaranteed on each input.
for (m,i),q in group(records,lambda x:(x['model'],x['id'])).items():
 seen={}
 for a,y in group(q,lambda v:v['arm']).items():
  u=0
  for v in y:seen[u,a]=v;u+=v['N']
 for pos,a in seen:
  if a!='A' or (pos,'SVIP')not in seen:continue
  s=seen[pos,'A'];v=seen[pos,'SVIP']
  pairs.append(dict(model=m,id=i,task=s['task'],first=pos+1,k_A=s['k'],k_SVIP=v['k'],N_A=s['N'],N_SVIP=v['N'],gap_A=s['tailgap'],gap_SVIP=v['tailgap']))
write('common_positions',pairs)
for (m,b),g in group(pairs,lambda r:(r['model'], 'SVIP_1' if r['k_SVIP']==1 else 'same_k' if r['k_SVIP']==r['k_A']else 'other')).items():
 coh.append(dict(model=m,group=b,matched_starts=len(g),**{k:avg(g,k)for k in ('k_A','k_SVIP','N_A','N_SVIP','gap_A','gap_SVIP')}))
write('common_position_summary',coh)
