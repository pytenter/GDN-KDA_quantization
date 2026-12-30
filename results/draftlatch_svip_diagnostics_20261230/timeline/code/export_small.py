from pathlib import Path as P
import hashlib,csv,json,sys
from collections import Counter
from audit import r,sha,ih
def export(m,partial=False):
 tag=f'g14_{m}_b1'
 w=P('deploy',m);d=w/'out'/tag;jfile=w/'plans'/(tag+'.json');plan=r(jfile)[tag]
 cfg=r(P('identity.json'))
 assert sha(w/'engine.sha256')==cfg['code'][m]
 if not partial:assert r(d/'complete.json')==dict(passed=True,requests=len(plan['jobs']),suite='online')
 a=r(d/'manifest.json')
 assert a['gpu_uuid']==cfg['gpu'] and a['gpu']=='NVIDIA GeForce RTX 4090' and a['p0']['device']==0
 assert a['code_sha256']==sha(w/'src/online3.py') and a['protocol']==sha(jfile) and a['executions']==plan['jobs']
 assert a['controller']==sha(d/'controller.json') and r(d/'controller.json')==r(w/'frozen.json')
 assert a['ring']==32 and a['natural_stop'] and a['seed']==1 and a['sglang']=='0.5.19' and '--disable-cuda-graph' not in a['argv']
 assert a['kmax']==15 and a['p0']['fix']=='aligned2' and a['p0']['stage']=='m1formal'
 p=r(d/'physical.json');assert p['state_kv_dtype']=='torch.bfloat16' and p['ring_length']==32 and p['buffers']['temporal']['dtype']=='torch.float32'
 c=r(d/'captures.json');assert c['intervals']==14 and c['extend']==c['widths']==list(range(2,17)) and c['target']==32
 graph=r(d/'graphs.json')
 assert graph['target_split_count']==graph['draft_extend_split_count']==32 and graph['real_and_graph_batch']==1
 assert graph['draft_extend_widths']==graph['target_widths']==c['extend']
 assert r(d/'dl-dispatch.json')['route']==plan['route'] and r(d/'dl-dispatch.json')['graphs']==13
 assert r(d/'action-parity.json')['passed']
 assert not list(d.glob('*.divergence.json'))
 if not partial:assert len(list((d/'requests').glob('*.json')))==len(plan['jobs'])==48
 data=[];diag=[];traces={};candidates={};counter=Counter();div=[]
 for key,arm,rep in plan['jobs']:
  meta=plan['meta'][f'{key}:{arm}:{rep}']
  fname=f'early:speed8:{key}:{arm}:{rep}.json'
  f=d/'requests'/fname
  if partial and not f.exists():break
  x=r(f);ref=r(w/'out/refs/requests'/f'early:speed8:{key}:ar:0.json')
  assert x['job_id']==meta['job_id'] and x['assignment']==meta and x['protocol_sha']==sha(P('identity.json'))
  assert x['protocol']==sha(jfile) and x['method']==arm and x['key']==key and x['limit']==ref['limit']==plan['limits'][key]
  assert ref['protocol_sha']==cfg['pc'] and x['input_sha256']==ref['input_sha256'] and x['history_sha256']==ref['history_sha256']
  assert x['ids']==ref['ids'] and x['finish']==ref['finish'] and x['output_sha256']==ih(x['ids'])==ref['output_sha256']
  assert x['first_tokens']==1 and x['decode_tokens']==len(x['ids'])-1==x['output_tokens']-1
  assert x['packets'][0]==[1,x['first_packet']] and x['decode_seconds']==x['end']-x['first_packet'] and x['seconds']==x['end']-x['start']
  raw=d/'rounds'/f.name
  assert x['rounds_sha256']==sha(raw)
  rows=r(raw)
  assert len(rows)==x['rounds']==x['verify_count']-x['non_emitting_rounds']
  pos=1;sig=[];chains=[];extra=0
  task=meta['dataset']
  for j,z in enumerate(rows):
   k=z['k'];l=z['accepted'];inc=z['after']-pos
   assert z['before']==pos and inc>0 and inc<=l+1 and 0<=l<=k<=15 and z['graph'] and z['verify_width']==k+1
   assert z['draft_graph_steps']==k-1 and sum(z['bursts'])==k-1 and all(b==1 for b in z['bursts'])
   count=min(k,14) if arm=='svip-tuned' else min(k-1,13)
   assert z['decisions']==list(range(1,count+1))
   assert z['actions']==[-1]*(len(z['actions'])-1)+[k]
   assert z['wall_ns']>0 and z['sync_ns']>=0 and z['switch_ns']>=0
   assert ('extra_read' in z)==(arm=='dlwait' and k<15)
   extra+=int('extra_read' in z)
   sig.append([pos,z['after'],k,l,z['decisions'],z['actions']])
   if rep==0:
    assert len(z['reads'])==count+int('extra_read' in z)
    assert len(z['dl_chain'])==k+1
    chains.append(z['dl_chain'])
    diag.append(dict(model=m,task=task,method=arm,ix=j,start=pos,k=k,accepted=l,n=inc,**{q:z[q] for q in ('times','cal','reads')}))
    counter.update(t[0] for t in z['times'])
   else: assert 'times' not in z and 'dl_chain' not in z and 'reads' not in z
   pos=z['after']
  assert pos==len(x['ids']) and x['decisions']==sum(len(z['decisions']) for z in rows)
  refcode=(task,'S' if arm.startswith('dl') else 'V')
  if sig!=traces.setdefault(refcode,sig):div.append((task,arm,rep,'actions'))
  if not rep and candidates.setdefault(refcode,chains)!=chains:div.append((task,arm,rep,'candidate'))
  data.append(dict(model=m,task=task,method=arm,rep=rep,decode=x['decode_tokens'],sec=x['decode_seconds'],rounds=len(rows),k=x['proposed'],accepted=x['accepted'],calls=x['decisions']+extra,extra=extra,sync_ms=sum(z['sync_ns']for z in rows)/1.e6,wall_ms=sum(z['wall_ns']for z in rows)/1.e6,stop=x['finish']['type']))
 print(m,len(data),'AR matched',len(diag),'trace rounds',dict(counter),'differences',div[:10])
 assert not div
 if not partial:
  assert len(candidates)==6 and len(traces)==6
  out=P('public');out.mkdir(exist_ok=True)
  with (out/(m+'_requests.csv')).open('w') as f:
   h=csv.DictWriter(f,fieldnames=data[0]);h.writeheader();h.writerows(data)
  import gzip
  with gzip.open(out/(m+'_time.jsonl.gz'),'wt') as f:
   for z in diag:f.write(json.dumps(z,separators=(',',':'))+'\n')
  (out/(m+'_verification.json')).write_text(json.dumps(dict(model=m,inputs=3,requests=len(data),original_AR_match=len(data),timed=sum(x['rep']>0 for x in data),trace_rounds=len(diag),matches=True,controller_sha=sha(w/'src/controller104.py'),engine_sha=sha(w/'src/online3.py'),graph_counts=counter,memory_peak_mib=r(d/'memory.json')['peak_mib']),indent=2))
if __name__=='__main__':export(sys.argv[1],len(sys.argv)>2)
