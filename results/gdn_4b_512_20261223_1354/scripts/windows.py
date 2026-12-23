"""Build observed request windows without padding, extrapolation or additional generation."""
import csv, gzip, itertools, math, sys
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
def read(f):
 with (gzip.open if f.suffix=='.gz' else open)(f,'rt',encoding='utf-8-sig',newline='') as g:yield from csv.DictReader(g)
def save(p,rr):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',newline='') as g:
  w=csv.DictWriter(g,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
P={x['key']:x for x in read(root/'plan/GDN_4B_32_manifest.csv')}
def collect(model):
 d=root/'data'/model
 req={(x['key'],x['method']):x for x in read(d/'requests.csv')}
 assert len(req)==(736 if model=='4B' else 704)
 if model=='4B':
  jobs=list(read(root/'plan/jobs_224.csv'))+list(read(root/'plan/jobs_512.csv'))
  assert list(req)==[(j['key'],j['method'])for j in jobs]
  for j,x in zip(jobs,req.values()):
   assert all(j[f]==x[f]for f in ('key','method','input_sha256','gpu','card_sequence'))
   assert x['limit']=='4096'
 out=[];delta=[];seen=set()
 def one(rid,rs):
  key,m=rid; q=P[key];x=req[rid];is_ar=m=='ar'
  assert x['device']==q['gpu'] and x['input_tokens']==q['input_tokens'] and x['input_sha256']==q['input_sha256']
  assert rid not in seen;seen.add(rid)
  assert x['first_tokens']=='1' and x['stop'] in ('stop','length')
  n=int(x['output_tokens']);s=float(x['seconds']);ds=float(x['decode_seconds']);tt=float(x['ttft'])
  assert 1<=n<=4096 and int(x['decode_tokens'])==n-1 and abs(s-ds-tt)<1e-7
  a=req[key,'ar']
  assert all(x[z]==a[z]for z in ('output_sha256','input_sha256','output_tokens','stop'))
  if not is_ar:
   assert len(rs)==int(x['rounds'])==int(x['verify_count'])-int(x['non_emitting'])
   assert all(int(x[k])==sum(y[j]for y in rs) for k,j in [('accepted','L'),('proposed','k'),('decisions','decisions'),('wall_ns','wall_ns'),('sync_ns','sync_ns'),('decode_tokens','N')])
   for i,y in enumerate(rs,1):
    k,L,N=y['k'],y['L'],y['N']
    assert i==y['round'] and y['device']==int(q['gpu']) and y['repeat']==int(x['repeat']) and 1<=N<=L+1<=k+1<=16 and (N==L+1 or i==len(rs))
    if m.startswith('fixed'):assert k==int(m[5:]) and y['decisions']==0
    elif m in ('linear11','linearM211'):assert y['decisions']==k-1 and k>=2
    elif m.startswith('svip-') or m=='dv':assert y['decisions']==min(k,14)
    elif m=='specpp':assert k>=2 and y['decisions']==min(k,14)-1
    elif m=='v3':assert 1<=y['decisions']<=min(k,14)
    else:raise ValueError(m)
    if model=='4B':assert y['verify_width']==k+1 and y['draft_graph_steps']==k-1 and y['graph']==1
   assert int(x['reads'])==sum(y['decisions']+y['extra_reads']for y in rs)
  for cap in (512,1024,2048,4096):
   count=min(cap,n);partial=n>cap
   if model=='9B' and is_ar and partial:continue
   meta={k:q[k]for k in 'key entropy context fold gpu first_fixed_k'.split()}
   acc=Counter();h=Counter();num=1;R=0
   for y in rs:
    if num>=count:break
    num+=y['N'];R+=1;h[y['k']]+=1
    for f in ('k','L','decisions','extra_reads','sync_ns','wall_ns'):acc[f]+=y[f]
   sched=acc['wall_ns']/1e9
   if not is_ar:assert num>=count and (num==n or partial)
   if not partial: seconds=s;decode=ds;basis='request'
   elif model=='4B':
    seconds=float(x[f't{cap}']);decode=seconds-tt;basis='stream_end_of_round'
    if not is_ar:assert num==int(x[f'n{cap}']),(key,m,num,x[f'n{cap}'])
   else:decode=sched;seconds=tt+sched;basis='scheduler_end_of_round'
   assert seconds>=decode>0 or (count==1 and decode>=0)
   row=dict(model=model,cap=cap,**meta,method=m,origin=x['stop'] if not partial else 'cut',time_basis=basis,ttft=tt,tokens=count,seconds=seconds,decode_tokens=count-1,decode_seconds=decode,decode_tps=(count-1)/decode if decode else '',e2e_tps=count/seconds,rounds=R or '',verify_count=(x['verify_count']if not partial else R)if not is_ar else '',non_emitting=(x['non_emitting']if not partial else '') if not is_ar else '',proposed=acc['k']if R else '',accepted=acc['L']if R else '',decisions=acc['decisions']if R else '',reads=acc['decisions']+acc['extra_reads']if R else '',sync_ns=acc['sync_ns']if R else '',round_sum_s=sched if R else '',crossing_tokens_not_counted=num-count if R else '',**{'k'+str(j):h[j] if R else '' for j in range(1,16)})
   out.append(row)
   if R:delta.append(dict(model=model,key=key,method=m,cap=cap,gpu=q['gpu'],time_basis=basis,round_sum_s=sched,decode_s=decode,delta_ms=1000*(decode-sched),pct=100*(decode-sched)/decode))
 for rid in req:
  if rid[1]=='ar':one(rid,[])
 for rid,g in itertools.groupby(read(d/'rounds.csv.gz'),lambda x:(x['key'],x['method'])):
  one(rid,[{f:int(z)for f,z in r.items() if f not in ('key','method')}for r in g])
 assert seen==set(req)
 dest=root/'tables'/model
 save(dest/'windows.csv',out);save(dest/'clock.csv',delta)
 print(model,'windows',len(out),'round sum check',len(delta),'missing short AR timestamps',4*len(req)-len(out))
if __name__=='__main__':
 for m in sys.argv[1:]or ['4B','9B']:collect(m)
