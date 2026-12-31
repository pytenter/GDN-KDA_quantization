"""Trace intervals are inclusive. Submission times and device times use different lanes."""
import gzip,json,csv,sys,math,statistics,collections
from statistics import mean,median
from pathlib import Path as P
data,out=map(P,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
def read(n):return list(csv.DictReader((data/(n+'.csv')).open()))
def write(n,x):
 with (out/(n+'.csv')).open('w',newline='')as h:
  w=csv.DictWriter(h,list(x[0]));w.writeheader();w.writerows(x)
def group(q,key):
 v=collections.defaultdict(list)
 for x in q:v[key(x)].append(x)
 return v
def quant(q,p):return sorted(q)[round((len(q)-1)*p)]
def metric(q,k):return [x[k]for x in q if x[k]!='']
def div(a,b):return a/b if b else ''
def avg(q):return mean(q) if q else ''
def zsum(q):return sum(q) if q else 0
def calc(z):
 c=collections.defaultdict(list)
 for label,x,y,g,i in z['times']:c[label].append((x,y,g,i))
 return c
def avgfields(v,fs):return {f:avg(metric(v,f))for f in fs}
def base(z):return {k:z[k]for k in ('model','id','task','arm','index','k','N')}
def span(c,key,i=2):
 a,b=c[key+'+'],c[key+'-'];assert len(a)==len(b)
 assert all(x[3]==y[3]for x,y in zip(a,b))
 return sum(y[i]-x[i] for x,y in zip(a,b))
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))
def scalar(z):return sum(t-s for s,t in z['reads'])
ar=[];sd=[];checks=[];last=None;cal={}
with gzip.open(data/'time.jsonl.gz','rt')as f:
 for z in map(json.loads,f):
  c=calc(z);a=z['arm'];k=z['k'];m=z['model'];idx=z['index']
  h=(m,z['id'],a);r=z['cal'];assert abs(r[2]-1)<.002
  cal[h]=dict(model=m,id=z['id'],arm=a,start_bracket_us=r[0],end_bracket_us=r[1],warp_ppm=(r[2]-1)*1e6)
  q=base(z);q.update(host_wait=scalar(z))
  if a=='AR':
   assert c['ar_graph+'][0][3]==c['sample-'][0][3]
   t=c['ar_graph+'][0];b=c['ar_graph-'][0];e=c['sample-'][0]
   q.update(graph=span(c,'ar_graph'),sampler=span(c,'sample'),graph_submit=span(c,'ar_graph',0),sample_submit=span(c,'sample',0),process=z['proc'][1]-z['proc'][0],gpu_between=c['sample+'][0][2]-b[2],start_gap=t[2]-last[0] if idx else '',post_sample=t[2]-last[1]if idx else '',submit_gap=t[0]-last[2] if idx else '',submit_lead=t[2]-t[0],prev_wait_after_launch=overlap(last[3],last[4],t[0],e[2]) if idx else '')
   if idx:assert last[5]==h
   last=(t[2],e[2],t[0],z['reads'][0][0],z['reads'][-1][1],h)
   if z['N']:ar.append(q)
   continue
  assert len(c['draft_segment+'])==k-1
  s=c['draft_segment-'][-1] if k>1 else c['seed-'][-1]
  l=c['draft_segment+'][-1] if k>1 else c['seed+'][-1]
  assert k>=1 and z['reads']
  t=c['target_verify_graph+'][0];p=c['draft_total-'][0];u=c['prepare+'][0];v=c['prepare-'][0];ve=c['target_verify-'][0]
  assert t[3]==s[3]
  # Feature/threshold event records occur before the blocking call. Exact D2H completion is interval-censored.
  final_wait=(a in ('C','D')and k<15) or (a in ('SVIP','Step') and k<15)
  ready=(s if a=='C' else c['extra_threshold-'][-1] if a=='D' and k<15 else c['predict-'][-1]) if final_wait else None
  launch=c['forward+'][0][2]
  q.update(read_n=len(z['reads'])-int(k<15 and a in ('C','D')),wait_inherited=max(0, min(z['reads'][0][1],launch)-z['reads'][0][0]),
    wait_after_start=sum(b-max(a,min(b,launch)) for a,b in z['reads']),draft_gpu_span=span(c,'draft_total'),mtp=span(c,'draft_segment'),seed=span(c,'seed'),feature=span(c,'feature'),predict=span(c,'predict'),extra_entropy=span(c,'extra_entropy'),extra_threshold=span(c,'extra_threshold'),mtp_count=k-1,
    last_gpu_done=s[2],last_submit=l[0],last_device=s[2]-l[2],last_host=l[1],ready_gpu=ready[2]if ready else '',wait_entry=z['reads'][-1][0]if final_wait else '',wait_return=z['reads'][-1][1]if final_wait else '',last_wait=z['reads'][-1][1]-z['reads'][-1][0]if final_wait else '',ready_to_host=z['reads'][-1][1]-ready[2]if final_wait else '',
    cpu_prep=t[0]-p[0],prepare_begin=u[0],prepare_end=v[0],meta_host=v[0]-u[0],meta_dev=span(c,'prepare'),host_submit=t[0],verify_dev_start=t[2],submit_ahead=s[2]-t[0],prep_covered=overlap(p[0],t[0],l[2],s[2]),prep_start_rel=p[0]-s[2],prepare_start_rel=u[0]-s[2],handoff=s[2]-c['draft_total-'][0][0],
    last_gap=t[2]-s[2],verify_graph=span(c,'target_verify_graph'),ver_inclusive=span(c,'target_verify'),accept_commit=ve[2]-c['target_verify_graph-'][0][2],extend_graph=span(c,'draft_extend_graph'),extend_incl=span(c,'draft_extend'),after_ver=c['forward-'][0][2]-ve[2],switch_to_ver=t[2]-p[2],ctrl_span=span(c,'feature')+span(c,'predict'),graph_submit=span(c,'draft_segment',0))
  sd.append(q)
write('event_calibration',list(cal.values()))
for n,q in [('ar',ar),('sd',sd)]:
 with gzip.open(out/(n+'_events_us.csv.gz'),'wt',newline='')as f:
  w=csv.DictWriter(f,list(q[0]));w.writeheader();w.writerows(q)
A=[]
for dim in ('all','task','id'):
 for (m,d),q in group(ar,lambda v:(v['model'],v[dim]if dim!='all'else 'all')).items():
  A.append(dict(model=m,scope=dim,task=d,n=len(q),adjacent=len(metric(q,'start_gap')),**avgfields(q,list(q[0])[7:]),median_post_sample=median(metric(q,'post_sample')),p95_host_wait=quant(metric(q,'host_wait'),.95)))
write('ar_trace_us',A)
fields='host_wait wait_inherited wait_after_start draft_gpu_span mtp seed feature predict extra_entropy extra_threshold last_device last_wait ready_to_host cpu_prep meta_host meta_dev submit_ahead prep_covered prep_start_rel prepare_start_rel last_gap verify_graph ver_inclusive accept_commit extend_graph extend_incl after_ver switch_to_ver ctrl_span'.split()
S=[];G=[];abcd_ids={(v['model'],v['id']) for v in sd if v['arm']=='D'}
for panel,core in [('base',[v for v in sd if v['arm']in ('A','Step','SVIP')]),('four',[v for v in sd if v['arm']in 'ABCD' and (v['model'],v['id'])in abcd_ids])]:
 for scope in ['all','task','id','class','k']:
  def glob(v):
   if scope=='class':return '1' if v['k']==1 else '15'if v['k']==15 else '2-14'
   return 'all' if scope=='all'else v[scope]
  for (m,d,a),q in group(core,lambda v:(v['model'],glob(v),v['arm'])).items():
   counts=lambda field:zsum(metric(q,field))
   n=counts('N');l=len(q);mt=counts('mtp_count');calls=counts('read_n')
   S.append(dict(panel=panel,model=m,scope=scope,level=d,arm=a,rounds=l,delivered=n,mean_k=mean(metric(q,'k')),N=n/l,reads=calls,**avgfields(q,fields),gap_p50=median(metric(q,'last_gap')),gap_p95=quant(metric(q,'last_gap'),.95),host_early=sum(v['submit_ahead']>0 for v in q)/l,mtp_us=div(counts('mtp'),mt),mtp_submit=div(counts('graph_submit'),mt)))
   for f,r in [('mtp',mt),('feature',calls),('predict',calls),('host_wait',calls+(l-sum(v['k']==15 for v in q) if a in ('C','D')else 0)),('last_gap',l),('verify_graph',l),('accept_commit',l),('extend_graph',l),('extend_incl',l),('ver_inclusive',l),('prep_covered',l)]:
    G.append(dict(panel=panel,model=m,scope=scope,level=d,arm=a,stage=f,delivered=n,calls=r,calls_per_1k=r*1000/n,us_per_call=div(counts(f),r),ms_per_1k=counts(f)/n))
write('segments_us',S);write('per_1k',G)
over=[];C=[]
for (m,i,j),rs in group([v for v in sd if v['arm']in 'ABCD'],lambda v:(v['model'],v['id'],v['index'])).items():
 if len(rs)==1:continue
 assert len(rs)==4 and len({(v['k'],v['N'])for v in rs})==1
 by={v['arm']:v for v in rs}
 for a,b in [('B','A'),('C','A'),('D','A'),('D','B'),('D','C')]:
  t=by[a];s=by[b]
  over.append(dict(model=m,id=i,task=t['task'],index=j,k=t['k'],diff=a+'-'+b,**{f:t[f]-s[f] for f in ['last_gap','cpu_prep','meta_host','prep_covered','submit_ahead','last_device','verify_graph']}))
for (m,kind,d),q in group(over,lambda z:(z['model'],'15'if z['k']==15 else '<15',z['diff'])).items():
 C.append(dict(model=m,k=kind,diff=d,n=len(q),**avgfields(q,list(q[0])[6:]),median_gap=median(metric(q,'last_gap'))))
write('trace_diff_us',C)
T=[]
for (m,d),qs in group(read('telemetry'),lambda x:(x['model'],x['stage'])).items():
 q=[z for z in qs if int(z['util_pct'])>=80]
 if q:T.append(dict(model=m,stage=d,n=len(q),**{f:mean(float(x[f])for x in q)for f in ['sm_MHz','mem_MHz','power_W','temp_C']},peak_MiB=max(int(x['used_MiB'])for x in qs),max_compute=max(int(x['compute_processes'])for x in qs)))
write('telemetry_active',T)
print('calibrated traces',len(cal),'max bracket/2 us',max(max(x['start_bracket_us'],x['end_bracket_us'])/2 for x in cal.values()),'emitting probes AR/SD',len(ar),len(sd))
