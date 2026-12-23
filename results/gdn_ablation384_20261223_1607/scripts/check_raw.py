"""Reconstruct timings from anonymized packets and delivery counts from graph records."""
from pathlib import Path
import gzip,csv,json,math,collections,itertools
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';TABLES=ROOT/'tables'
def load(f):
 with (gzip.open if str(f).endswith('.gz') else open)(f,'rt',encoding='utf-8-sig')as stream:yield from csv.DictReader(stream)
def save(f,rows):
 with open(f,'w',newline='')as stream:
  t=csv.DictWriter(stream,fieldnames=rows[0].keys());t.writeheader();t.writerows(rows)
def assert_equal(a,b):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=2e-12),(a,b)
def replay():
 jobs=list(load(ROOT/'plan/jobs_384.csv'));rc=list(load(ROOT/'receipts_384.csv'))
 assert len(jobs)==len(rc)==384
 index={x['job_id']:x for x in rc}
 assert len(index)==384
 for j in jobs:
  assert all(index[j['job_id']][n]==v for n,v in j.items())
 packets={};events={};profile=[];kk={}
 for job,grp in itertools.groupby(load(DATA/'packets.csv.gz'),key=lambda a:a['job_id']):
  p=list(grp);r=index[job]
  assert job not in packets and [int(a['packet'])for a in p]==list(range(len(p)))
  n=[int(a['tokens'])for a in p];t=[float(a['offset_s'])for a in p]
  assert n[0]==1 and n[-1]==int(r['output_tokens']) and all(a<b for a,b in zip(n,n[1:])) and all(a<=b for a,b in zip(t,t[1:]))
  assert_equal(t[0],float(r['ttft']));assert_equal(t[-1],float(r['last_packet']))
  # The last nonempty packet precedes stream completion. The protocol uses stream completion.
  assert t[-1]<=float(r['seconds'])
  packets[job]=[n[-1]-1,float(r['seconds'])-t[0],n[-1],float(r['seconds']),len(p),t[-1]]
 for job,grp in itertools.groupby(load(DATA/'rounds.csv.gz'),key=lambda a:a['job_id']):
  x=index[job];a=x['arm']; model=x['model']; key=x['key']
  s=collections.Counter();before=1;ks=collections.Counter()
  em=events[model,key,a]={}
  for j,r in enumerate(grp):
   k,l,t,w,sync,sw=[int(r[i]) for i in 'k accepted after wall_ns sync_ns switch_ns'.split()]
   n=t-before
   assert int(r['round'])==j and before==int(r['before']) and 1<=n<=l+1<=k+1<=16
   assert n==l+1 or t==int(x['output_tokens'])
   assert int(r['verify_width'])==k+1 and r['graph']=='1' and w>0
   obs,actions,bursts=([int(a)for a in r[z].split()]for z in ('decisions','actions','bursts'))
   assert obs[0]==1 and len(obs)==len(actions)>0 and sum(bursts)==int(r['draft_graph_steps'])==k-1
   assert actions[-1]==k and all(v<0 and m-v==b for m,v,b in zip(obs,actions,obs[1:]))
   if a!='V3':assert obs==list(range(1,len(obs)+1))
   if a in ['M1','STATIC','TAU40','M2']:assert k==len(actions)+1
   if a=='NOLOCK':assert k==len(actions) or k==15
   if a=='C500':assert k in (len(actions),len(actions)+1)
   em[before]=(k,tuple(actions),l,n)
   s.update(proposed=k,accepted=l,delivered=n,rounds=1,decisions=len(obs),wait_ns=sync,switch_ns=sw,sched_ns=w,clip=l+1-n,raw_first=int(l==0),raw_all=int(k==l),locked_extra=int(k>obs[-1]))
   ks[k]+=1;before=t
  assert before==int(x['output_tokens'])
  for src,dst in [('wait_ns','total_wait_ns'),('switch_ns','total_switch_ns'),('clip','clipped')]+[(n,n)for n in 'rounds proposed accepted decisions'.split()]:assert s[src]==int(x[dst]),(job,src)
  dt,tm,tok,sec,pct,end=packets[job]
  assert dt==int(x['decode_tokens'])==s['delivered'] and s['rounds']+int(x['non_emitting_rounds'])==int(x['verify_count'])
  assert_equal(tm,float(x['decode_seconds']))
  assert (model,key,a)not in kk;kk[model,key,a]=ks
  profile.append(dict(job_id=job,model=model,key=key,arm=a,gpu=x['gpu'],context=x['context'],entropy=x['entropy'],fold=int(x['fold']),**s,decode_n=dt,decode_sec=tm,full_n=tok,full_sec=sec,packets=pct,tail_s=sec-end,verify=int(x['verify_count']),empty=int(x['non_emitting_rounds']),stop=x['stop'],ttft=sec-tm))
 assert len(kk)==len(packets)==384
 save(TABLES/'reconstructed.csv',profile)
 print('Verified',len(profile),'requests',sum(s['rounds']for s in profile),'emitting rounds',sum(s['packets']for s in profile),'packets')
 return profile,events,kk
if __name__=='__main__':replay()
