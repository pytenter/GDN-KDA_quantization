from post4 import *
from pathlib import Path
import hashlib,os,time,shutil,sys
d=Path('release4'); d.mkdir(exist_ok=True)
def put(p,v):dump(d/p,v)
def take(v,ks):return {k:v[k] for k in ks.split() if k in v}
def emit(name,ls):
 f=d/(name+'.jsonl')
 with f.with_suffix('.tmp').open('w') as out:
  for x in ls:out.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
 f.with_suffix('.tmp').replace(f)
def record(stage):
 proof=rd('plans/'+stage+'.sources')
 man=rd('out/'+stage+'/manifest.json')
 assert sha('plans/'+stage+'.sources')==man['protocol']
 keys='suite methods cap kmax sglang torch cuda triton natural_stop seed ring p0 protocol executions controller code_sha256'
 meta=take(man,keys)
 argv=man['argv'][:]
 for i,a in enumerate(argv):
  if a.startswith('/'):argv[i]='$MODEL'
  if argv[i-1] in ('--port','--host','--encoder-bootstrap-port'):argv[i]='[local]'
 meta['argv']=argv
 meta['actual_max_new_tokens']=proof['limit']
 meta['source']=proof['hashes']
 meta.update(physical=rd('out/'+stage+'/physical.json'),peak_mib=rd('out/'+stage+'/memory.json')['peak_mib'])
 if man['suite']!='ar':
  folder=Path('out')/stage
  assert len(rd(folder/'mtp_check.json'))==15
  meta.update(mtp_digest=sha(folder/'mtp_check.json'),draft=rd(folder/'draft_kv.json'),graphs=rd(folder/'captures.json'),parity=rd(folder/'action-parity.json'))
  assert meta['graphs']['extend']==list(range(2,17)) and meta['graphs']['target']==32
 return meta
def export_reqs(mapping,label):
 rows=[];steps=[];seen=set()
 for card,table in mapping.items():
  for (k,m),(a,t) in table.items():
   key=card,k,m
   assert key not in seen;seen.add(key)
   ref=table[k,'ar'];compare(ref,(a,t))
   x=take(a,'gpu groupid group key method entropy input_tokens input_sha256 output_tokens output_sha256 first_tokens ttft seconds decode_seconds decode_tokens finish limit verify_count rounds proposed accepted non_emitting_rounds torch_allocator graph_histogram protocol')
   x['finish']=x['finish']['type']
   rows.append(x)
   for j,y in enumerate(t):
    v=take(y,'before after k accepted verify_width graph changed_width sync_ns switch_ns wall_ns forward_wall_ns draft_graph_steps decisions actions bursts')
    if 'ring_before' in y:v.update(ring_before=y['ring_before'],ring_after=y['ring_after'],checks=len(y.get('checked_actions',[])),finite_argmax=True)
    steps.append(dict(gpu=card,key=k,method=m,idx=j,**v))
 emit(label,rows);emit(label+'_rounds',steps)
def export_forks(tag,cost):
 trials=[];diag=[];marks=[]
 for i in (0,1):
  for v in checkfork(i,tag,cost):
   ident=take(v,'key group prefix generated position')
   ident.update(gpu=i)
   marks.append(dict(**ident,**take(v,'L plan equal_chain equal_accept snapshot state prefix_kv seed_hash ring0 protocol')))
   for b in v['rows']+v['diag']:
    data=dict(**ident,**take(b,'method variant k n wall_ns events decisions actions bursts sync_ns verify_width graph switch_ns reads ring stages repeat order forecast'))
    data.update(proposal_hash=hh(b['cand']),delivery_hash=hh(b['output']))
    (diag if b['events'] else trials).append(data)
 name='ctrl' if cost else 'fork'
 emit(name,trials);emit(name+'_events',diag);emit(name+'_points',marks)
if __name__=='__main__':
 stage=int(sys.argv[1]);assert 0<=stage<=4
 configs={};use=[]
 pre=rd('p0pass.json')
 ar=pre['ar'];sp=pre['spec']
 use+=[ar,sp];put('p0.json',pre)
 export_reqs({i:cases(ar,i)|cases(sp,i) for i in range(2)},'short')
 put('mtp.json',rd('out/'+sp+'0/mtp_check.json'))
 put('model.json',rd('fingerprint4.json'));put('questions.json',Q)
 for i in range(2):
  folder=Path('out')/(sp+str(i))
  put('checks'+str(i)+'.json',{x:rd(folder/(x+'.json')) for x in ['switches','numeric','eager-graph','action-parity']})
 if stage>=1:
  use+=['p1ar','p1n'];export_reqs({i:check1(i) for i in range(2)},'screen')
  put('champions.json',lock())
 if stage>=2:
  use+=[sys.argv[2]];export_forks(sys.argv[2],False)
  put('prices.json',rd('prices.json'))
  put('anchors.json',rd('anchors.json'))
 if stage>=3:
  use+=[sys.argv[3]];export_forks(sys.argv[3],True)
 if stage==4:
  use+=['confirmAR','confirmSpec']
  export_reqs({i:final(i) for i in range(2)},'confirm')
 for t in use:
  for i in range(2):configs[t+str(i)]=record(t+str(i))
 put('runs.json',configs)
 print('exported stages 0..',stage)
