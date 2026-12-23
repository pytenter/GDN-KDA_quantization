"""Offline. Resolve the release directory from argv or use the repository-local run."""
import sys,gzip,csv,hashlib,json,itertools,math
from pathlib import Path
from collections import Counter,defaultdict
from replicate import cross
def get(p):return json.loads(p.read_bytes())
def records(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else open(p,encoding='utf-8-sig')) as f:yield from csv.DictReader(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def confirm(folder,repo,Q):
 sys.path.insert(0,str(Q))
 import pipeline as pipe
 frozen=get(folder/'frozen.json')
 jobs,refs=pipe.preflight(repo)
 assert get(folder/'status.json')['state']=='DONE' and (folder/'ops/exit_code').read_text().strip()=='0'
 assert frozen['queues']=={k:sha(v)for k,v in pipe.FILES.items()}
 decide=get(folder/'decision.json')
 assert decide['stats_sha256']==sha(folder/'P1/stats.json')
 sig={};checks={}
 assert (folder/'P2').exists()==decide['run_p2']
 for ph in ['P1','P2'] if decide['run_p2'] else ['P1']:
  D=folder/ph
  for file,s in get(D/'COMPLETE.json').items():assert sha(D/file)==s
  q=get(D/'audit.json')
  assert all(q[key] is True for key in pipe.AUDIT_KEYS)
  assert q['protocol']==frozen['protocol']
  rows=[r for i in (0,1)for r in records(D/f'gpu{i}.csv')]
  jobs_by_id={r['job_id']:r for r in rows};assert len(jobs_by_id)==len(rows)==len({x['raw_sha']for x in rows})==256
  assert len(rows)==len(jobs[ph])
  for row,expected in zip(rows,jobs[ph],strict=True):
   assert all(row[k]==v for k,v in expected.items())
   ref=refs[row['gpu'],row['model'],row['key']]
   assert all(row[k]==ref[k]for k in ('input_tokens','input_sha256','output_tokens','output_sha256','first_tokens','decode_tokens','stop'))
   assert row['ids_equal']==row['fresh']=='1' and row['phase']==ph and row['protocol']==frozen['protocol']and row['run_id']==frozen['run_id']
  verified=set();count=0
  for key,seq in itertools.groupby(records(D/'rounds.csv.gz'),lambda r:r['job_id']):
   assert key not in verified
   row=jobs_by_id[key];pos=1
   totals=Counter();hist=[0]*15;digest=hashlib.sha256()
   for i,z in enumerate(seq):
    k=int(z['k']);l=int(z['accepted']);n=int(z['after'])-pos;ext=int(z['one_more'])
    ds=list(map(int,z['decisions'].split()));actions=list(map(int,z['actions'].split()))
    assert int(z['round'])==i and int(z['before'])==pos and 1<=k<=15 and int(z['width'])==k+1 and int(z['draft_graph_steps'])==k-1 and z['graph']=='1'
    assert 1<=n<=l+1<=k+1 and (n==l+1 or int(z['after'])==int(row['output_tokens']))
    assert ds==list(range(1,len(ds)+1)) and len(ds)<=14 and actions==[-1]*(len(ds)-1)+[k] and k in (len(ds),len(ds)+1)
    if row['arm'] in ('A','B','FULL40','STATIC40'):assert k==len(ds)+1
    if row['arm']=='STATIC40':assert k==5
    if row['arm']=='NOLOCK40':assert k==len(ds) or k==15
    if row['arm'] not in ('A','B','FULL40'):assert ext==0
    assert ext in [0,1] and int(z['wall_ns'])>0
    hist[k-1]+=1;count+=1
    totals.update(dict(proposed=k,accepted=l,delivered=n,one_more=ext,terminal_plus=int(k>len(ds)),decisions=len(ds),reads=len(actions),wait_ns=int(z['wait_ns']),switch_ns=int(z['switch_ns']),wall_ns=int(z['wall_ns']),rounds=1))
    digest.update(bytes([k,l,n,len(ds),ext]+[a+1 for a in actions]))
    pos+=n
   assert all(int(row[k])==v for k,v in totals.items())
   assert pos==int(row['output_tokens']) and hist==list(map(int,row['depth_hist'].split()))
   assert digest.hexdigest()==row['action_sha']
   tag=row['model'],row['key'],('B' if row['arm']=='FULL40' else row['arm'])
   if tag in sig:assert sig[tag]==digest.hexdigest()
   sig[tag]=digest.hexdigest(); verified.add(key)
  assert len(verified)==256 and count==q['rounds']
  executed={r['job_id']:r for r in records(D/'execution.csv')}
  assert set(executed)==set(jobs_by_id)
  packets=0;seen=set();maxerr=0
  for job,series in itertools.groupby(records(D/'packets.csv.gz'),lambda r:r['job_id']):
   pos=0;prev=0;row=jobs_by_id[job];end=float(executed[job]['end'])
   assert job not in seen
   for i,z in enumerate(series):
    assert int(z['packet'])==i and int(z['n'])>pos and prev<=float(z['offset'])<=end
    pos,prev=int(z['n']),float(z['offset'])
    if not i:ttft=prev;first=pos
    packets+=1
   assert pos==int(row['output_tokens']) and first==1 and first==int(row['first_tokens'])
   diff=abs((end-ttft)-float(row['decode_seconds']))
   assert diff<1.e-7 and ttft==float(row['ttft']) and end==float(row['seconds']) and prev==float(row['last_packet_s'])
   maxerr=max(maxerr,diff)
   row.update(seconds=str(end),ttft=str(ttft),decode_seconds=str(end-ttft),decode_tokens=str(pos-first))
   seen.add(job)
  assert len(seen)==256
  stats=get(D/'stats.json');ind=cross(rows,ph,stats)
  if ph=='P1':
   assert all(ind[m]['B/A']['decode']['ci95_pct'][0]>-.5 for m in ('9B','4B'))==decide['run_p2']
   assert decide['selected']==('TAU40' if decide['run_p2'] else 'M1')
  checks[ph]=dict(n=len(rows),rounds=count,packets=packets,max_error_seconds=maxerr,review='reconstructed actions, delivery, request and packet clocks, independent inverse-time CI')
 if not decide['run_p2']:
  old=pipe.historical_m1(repo,refs)
  cross(list(records(repo/pipe.ROOT/'receipts_384.csv')),'OLD',old)
  assert old==get(folder/'historical_M1.json')
  checks['history']='384, identity and intervals verified'
 return checks
if __name__=='__main__':
 folder=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'sanitized')
 root=folder.parent
 print(json.dumps(confirm(folder,root/'repo',root/'GDN_P1_P2_4090'),indent=2))

