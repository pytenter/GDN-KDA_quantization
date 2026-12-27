"""Run in the private CPU environment on the original raw GPU run. No tokens exported."""
import os,hashlib,struct,datetime,json
from pathlib import Path
from collections import Counter
import sys
r=Path(sys.argv[1]);q=r.with_name(r.name+'_ops')
def rd(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(xs):return hashlib.sha256(struct.pack('<%dI'%len(xs),*xs)).hexdigest()
g=rd(r/'GENERATION_OK.json')
assert g['rows']==11864 and g['checked_spec']==5932
assert g['protocol']==sha(r/'dual.json') and g['predictions']==sha(r/'private/predictions.jsonl')
clock=datetime.datetime.fromisoformat((q/'started').read_text().strip())
out={}
for i,m in enumerate(['9B','4B']):
 d=r/'lanes'/m;w=d/'deploy'/m; data=rd(w/'input-tokens.json')
 cap=rd(d/'protocol.json');done=rd(d/'GENERATION_OK.json')
 assert done['rows']==5932 and done['checked_spec']==2966
 assert done['predictions']==sha(d/'private/predictions.jsonl')
 assert g['model_protocols'][m]==sha(d/'protocol.json')==done['protocol']
 assert cap['gpu']==i and cap['context']==8192 and cap['limit']==2048
 a1={};qual=0;counts=Counter();match=Counter();peak={};maxin=0
 for a in ('A1','A0','Spec'):
  probe=w/'out'/('probe'+m+a)
  qc=rd(probe/'complete.json')
  assert qc['passed'] and (d/'checks'/(probe.name+'.json')).exists()
  qual+=qc['requests']
  p=w/'out'/('quality'+m+a);f=rd(p/'manifest.json')
  assert f['gpu_uuid']==cap['uuid']==rd(r/'dual.json')['uuids'][m]
  assert f['p0']['fix']==('original' if a=='A0' else 'aligned2')
  args=f['argv'];assert '--disable-cuda-graph' not in args and f['cap']==2048
  assert [int(args[args.index(x)+1]) for x in ('--context-length','--max-total-tokens','--tp-size','--max-running-requests')]==[8192,8224,1,1]
  assert rd(p/'complete.json')['passed'] and (d/'checks'/(p.name+'.json')).exists()
  v=rd(p/'physical.json')
  assert v['buffers']['temporal']['dtype']=='torch.float32' and v['state_kv_dtype']=='torch.bfloat16' and v['ring_length']==32
  if a=='Spec':
   graph=rd(p/'graphs.json');assert graph['target_split_count']==graph['draft_extend_split_count']==32
  peak[a]=rd(p/'memory.json')['peak_mib']
  seen=set()
  for file in (p/'requests').glob('*.json'):
   x=rd(file);key=x['key']; t=key.split('-')[0]
   assert t in ('GSM','HE') and x['limit']==2048 and len(x['ids'])==x['output_tokens']<=2048 and x['output_sha256']==digest(x['ids'])
   assert x['input_sha256']==digest(data[key]['input_ids']) and x['input_tokens']==len(data[key]['input_ids'])
   maxin=max(maxin,x['input_tokens'])
   result=(x['input_sha256'],x['ids'],x['output_tokens'],x['finish'])
   arm=('Fixed' if x['method'].startswith('fixed') else 'TAU40') if a=='Spec' else a
   if arm=='Fixed': assert x['method']=='fixed'+('5' if t=='GSM' else ('8' if m=='9B' else '7'))
   elif arm=='TAU40':assert x['method']=='linearTau11'
   else:assert x['method']=='ar'
   assert (key,arm) not in seen;seen.add((key,arm));counts[arm+'_'+t]+=1
   if a=='A1':a1[key]=result
   elif a=='Spec':assert result==a1[key];match[arm+'_'+t]+=1
   else:match[arm+'_'+t]+=int(result==a1[key])
  assert len(seen)==(2966 if a=='Spec' else 1483)
 assert qual==8 and maxin+2048+32<=8192 and len(a1)==1483
 finished=datetime.datetime.fromtimestamp((d/'GENERATION_OK.json').stat().st_mtime,clock.tzinfo)
 out[m]=dict(gpu=i,qualification=qual,max_input=maxin,formal=sum(counts.values()),per_method=counts,match_A1=match,peak_MiB=peak,started=clock.isoformat(),finished=finished.isoformat(timespec='seconds'),elapsed_seconds=round(finished.timestamp()-clock.timestamp(),3))
print(json.dumps(out,indent=2))
