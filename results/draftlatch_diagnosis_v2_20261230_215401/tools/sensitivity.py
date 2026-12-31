"""Whole-unit stability and paired marker validation. No repetitions treated as independent tasks."""
import collections,csv,json,gzip,sys,math,statistics
from pathlib import Path as P
from statistics import mean,median
root,st=map(P,sys.argv[1:3]);src=root/'raw'
if len(sys.argv)>3:src=P(sys.argv[3])
def read(p):return list(csv.DictReader(p.open()))
def dump(n,z):
 with (st/(n+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(z[0]));w.writeheader();w.writerows(z)
def grp(z,key):
 d=collections.defaultdict(list)
 for r in z:d[key(r)].append(r)
 return d
def total(g,k):return sum(float(r[k])for r in g)
def rate(g):return total(g,'decode_n')/total(g,'decode_s')
def geo(z):return math.exp(sum(math.log(z[d])*v for d,v in [('MT',.25),('GSM',.25),('HE',.25),('8K',.125),('32K',.125)]))
panel=read(root/'panel.csv')
units={i+1:p['unit'] for i,p in enumerate(panel)}
uid={v:i+1 for i,v in enumerate(dict.fromkeys(units.values()))}
assert len(panel)==12 and len(uid)==10
requests=read(src/'requests.csv')
small=[];stability=[];quantity=[];ar=[]
for m,mr in grp([x for x in requests if x['rep']!='0'],lambda r:r['model']).items():
 if len(mr)!=189:continue
 for i in ('AR','A','SVIP','Step'):
  z=[r for r in mr if r['arm']==i]
  assert len(z)==36
  n=total(z,'decode_n');ro=total(z,'rounds')
  quantity.append(dict(model=m,arm=i,N=int(n),timed_s=total(z,'decode_s'),tps_pooled=rate(z),rounds=int(ro),verifications=int(total(z,'verifies')),avg_k=total(z,'proposed')/ro if ro else '',avg_L=total(z,'accepted')/ro if ro else '',avg_N=n/ro if ro else '',ms=total(z,'decode_s')*1e3/ro if ro else '',decisions_1k=total(z,'calls')*1e3/n,mtp_1k=(total(z,'proposed')-ro)*1e3/n))
 for r in mr:r['unit']=uid[units[int(r['id'])]]
 for arm in ('SVIP','Step','AR'):
  full=[r for r in mr if r['arm'] in (arm,'A')]
  def ratio(q):
   a,b=([r for r in q if r['arm']==aa]for aa in ('A',arm))
   assert total(a,'decode_n')==total(b,'decode_n')
   return rate(a)/rate(b)
  def macro(q):return geo({d:ratio(g) for d,g in grp(q,lambda r:r['task']).items()})
  whole=macro(full);win=[];loo=[];repeat=[]
  for unit,g in sorted(grp(full,lambda r:r['unit']).items()):
   assert len(g)==(12 if g[0]['task']=='MT'else 6)
   w=ratio(g);win.append(w>1);o=macro([r for r in full if r['unit']!=unit]);loo.append(o)
   small.append(dict(model=m,ref=arm,unit=unit,task=g[0]['task'],gain_pct=100*(w-1),without_unit_pct=100*(o-1)))
  for rep in ('1','2','3'):repeat.append(macro([r for r in full if r['rep']==rep]))
  stability.append(dict(model=m,ref=arm,n_units=len(win),wins=sum(win),gain_pct=100*(whole-1),loo_min_pct=100*(min(loo)-1),loo_max_pct=100*(max(loo)-1),rep_min_pct=100*(min(repeat)-1),rep_max_pct=100*(max(repeat)-1)))
dump('unit_effects',small);dump('stability',stability);dump('volume',quantity)
def ov(a,b,c,d):return max(0,min(b,d)-max(a,c))
z=[]
for r in map(json.loads,gzip.open(src/'time.jsonl.gz','rt')):
 a=r['arm'];k=r['k']
 if a not in ('A','B','C','D') or panel[r['id']-1]['rep4way']!='1':continue
 f=collections.defaultdict(list)
 for key,h,g,t,s in r['times']:f[key].append((h,g,t,s))
 assert len(r['reads'])==min(k-1,13)+int(a in ('C','D') and k<15)
 assert len(f['extra_entropy+'])==len(f['extra_threshold-'])==int(a in ('B','D')and k<15)
 u=f['prepare+'][0];v=f['prepare-'][0];end=f['draft_segment-'][-1];start=f['draft_segment+'][-1];t=f['target_verify_graph+'][0]
 assert start[3]==end[3]==t[3]
 rel=u[0]-end[2]
 assert start[2]<=end[2]<=t[2] and u[0]<=v[0]<=t[0]
 z.append(dict(model=r['model'],arm=a,depth='15'if k==15 else '2-14',relative_us=rel,meta_us=v[0]-u[0],meta_overlap_us=ov(start[2],end[2],u[0],v[0]),allprep_overlap_us=ov(start[2],end[2],f['draft_total-'][0][0],t[0]),target_gap_us=t[2]-end[2],submit_before=float(t[0]<end[2]),meta_before=float(rel<0)))
tab=[]
for (m,d,a),g in grp(z,lambda r:(r['model'],r['depth'],r['arm'])).items():
 tab.append(dict(model=m,depth=d,arm=a,n=len(g),**{k:mean(r[k]for r in g)for k in list(g[0])[3:]},median_rel=median(r['relative_us']for r in g),median_gap=median(r['target_gap_us']for r in g)))
dump('meta_overlap',tab)
comp=read(root/'components/components_us.csv')
assert len(comp)==196 and len(set(r['round'] for r in comp))==45
for r in comp:assert abs(sum(float(r[k])for k in list(r)[2:-1])-float(r['total']))<1e-4
dump('component_mean',[dict(metric=k,n=len(comp),mean_us=total(comp,k)/len(comp),median_us=median(float(r[k])for r in comp),share_pct=100*total(comp,k)/total(comp,'total'))for k in list(comp[0])[2:]])
print('Matched units, k=15 control and separate component trace OK')
def unit_cost(q,b):return 1000*total(q,b+'_ms')/total(q,b+'_n')
for m,rr in grp(read(root/'ar_request_pairs.csv'),lambda r:r['model']).items():
 assert len(rr)==448 and all(z['SH_n']==z['PC_n'] and z['SH_in']==z['PC_in']for z in rr)
 for s in ('all','0','1'):
  group=[r for r in rr if s=='all'or r['sh_shard']==s]
  for sample in ('all','io_equal'):
   items=[r for r in group if sample=='all' or r['io_equal']=='1']
   for cat in ('all','short','GSM','HE','MT','8K','32K'):
    q=[r for r in items if cat=='all'or cat==r['task']or cat=='short'and r['task']not in('8K','32K')]
    if not q:continue
    a,b,c=[unit_cost(q,b)for b in ('SH','PC','DL')]
    out=dict(model=m,sample=sample,original_shard=s,task=cat,n=len(q),SH_us=a,PC_us=b,DL_us=c,SH_less_PC=a-b,SH_less_DL=a-c)
    for other in ('PC','DL'):
     ds=[unit_cost([r],'SH')-unit_cost([r],other)for r in q]
     out[other+'_faster_n']=sum(x>0 for x in ds);out[other+'_paired_median_us']=median(ds)
    ar.append(out)
dump('ar_strata',ar)
starts=[];last_graph={}
for r in map(json.loads,gzip.open(src/'time.jsonl.gz','rt')):
 if r['arm']!='AR'or not r['N']:continue
 h=(r['model'],r['id'])
 x={name:(a,b,t)for name,a,b,t,s in r['times']}
 t0=x['forward+'][0];issue=x['ar_graph+'][0];sample=x['sample-'][2];launch=x['ar_graph+'][2]
 if h in last_graph:
  prev=last_graph[h];dur=issue-t0
  starts.append(dict(model=h[0],id=h[1],before_graph_us=dur,previous_overlap_us=ov(t0,issue,prev[0],prev[1]),after_prev_cpu_us=issue-prev[1],launch_gap_us=launch-prev[1],host_after_us=x['forward-'][0]-issue))
 last_graph[h]=launch,sample
dump('ar_prelaunch',[dict(model=m,n=len(q),**{k:mean(v[k]for v in q)for k in list(q[0])[2:]},overlap_pct=100*total(q,'previous_overlap_us')/total(q,'before_graph_us'))for m,q in grp(starts,lambda r:r['model']).items()])
cpu=read(root/'ar_probe/ar_meta.csv');assert len(cpu)==221
assert all(int(z['step'])==i and (not i or cpu[i-1]['sample_done_gpu']==z['previous_sample_gpu'])for i,z in enumerate(cpu))
cpu=cpu[1:]
hosts=[]
for name in ('load','metadata','ff','index','dedup','pick','update','inter_graph'):
 l,r=(name+'_start',name+'_end') if name!='inter_graph'else ('previous_sample_gpu','graph_gpu')
 dur=[float(z[r])-float(z[l])for z in cpu]
 tail=[max(0.,float(z[r])-max(float(z[l]),float(z['previous_sample_gpu'])))for z in cpu]
 assert min(dur)>0
 hosts.append(dict(label=name,pairs=len(dur),host_us=mean(dur),p50_us=median(dur),start_rel_us=mean(float(z[l])-float(z['previous_sample_gpu'])for z in cpu),end_rel_us=mean(float(z[r])-float(z['previous_sample_gpu'])for z in cpu),prior_overlap_us=mean(dur)-mean(tail),post_sample_us=mean(tail)))
dump('ar_replay_breakdown',hosts)
# Distribution check, retain every outlier. A robust description does not replace any measured elapsed time.
edges=collections.defaultdict(list);slow=[]
for j in map(json.loads,gzip.open(src/'time.jsonl.gz','rt')):
 if j['arm']=='AR':continue
 x=[u[3]for u in j['times']if u[0]=='predict-'];y=[u for u in j['times']if u[0]=='draft_segment+']
 for h,(a,b)in enumerate(zip(x,y)):
  delay=b[3]-a;edges[j['model'],j['arm']].append(delay)
  if delay>1000:
   slow.append(dict(model=j['model'],arm=j['arm'],id=j['id'],round_zero_based=j['index'],m=h+1,gpu_gap_us=delay,marker_to_return_us=j['reads'][h][1]-a,host_return_to_next_record_us=b[1]-j['reads'][h][1],record_to_device_us=b[3]-b[1]))
def dist(key,q):
 return dict(model=key[0],arm=key[1],n=len(q),mean_us=mean(q),median_us=median(q),p99_us=sorted(q)[round(.99*(len(q)-1))],max_us=max(q),over_1ms=sum(x>1000 for x in q))
dump('edge_tails',[dist(k,q)for k,q in edges.items()]);dump('probe_gaps_gt_1ms',slow)
