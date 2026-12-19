"""Verify the frozen source overlay, exposed inputs, effective state and timing lineage."""
from pathlib import Path
from src.shared import rows,stream,read,sha,write,put
import sys
def lineage(d,a,b):
 code=Path(__file__).parent
 for p in ['short.json','inputs.csv','models.json','anchors.json','assets.json']:
  assert sha(d/p)==sha(a/p)==sha(b/p)
 assert sha(code/'parent.sha')==sha(b/'finalo01.sha')
 scan={x['prefix_sha']:x for x in stream(a/'scan_branches.jsonl.gz') if x['band']=='32K'}
 refs={x['key']:x for x in rows(a/'scan_requests.csv')}
 assert len(refs)==32 and len(scan)==126
 clean=[];assert len(rows(d/'prior_actions.csv'))==124
 for z in stream(d/'replay_branches.jsonl.gz'):
  old=scan.pop(z['prefix_sha'])
  assert z['pos']==old['pos'] and z['turn']==old['turn'] and z['key']==old['key']
  fixed={x['k']:x for x in old['branches'] if x['kind']=='check' and x['code']=='Q'}
  for x in z['branches']:
   if x['kind']!='check':continue
   t=fixed[x['k']]
   for k in ['chain','raw_hash','state','conv','target_kv','draft_kv','next_seed','score_sha','L','N']:assert t[k]==x[k]
  clean.append(dict(key=z['key'],prefix_sha=z['prefix_sha'],pos=z['pos'],strict=int(z['strict']),previous_snapshot=old['snapshot'],snapshot=z['snapshot'],physical_equal=int(old['snapshot']==z['snapshot']),effective_checks=6))
 assert not scan
 write(d/'lineage.csv',clean)
 base=None;log=[]
 for phase in ['replay','32K','8K']:
  if not (d/(phase+'_environment.json')).exists():continue
  e=read(d/(phase+'_environment.json'))
  assert e['source']==sha(code/'source.sha')
  assert e['device']==rows(b/'sessions.csv')[0]['device']
  assert e['weights']==read(b/'closed_environment.json')[0]['weights']
  fixed={k:e[k] for k in ['device','gpu','torch','triton','sglang','cuda','python','numeric','source','argv','weights','mtp','route','state','splits']}
  if base is None:base=fixed
  assert base==fixed
  assert e['state']['cache_len']==32 and e['state']['buffers']['temporal']['shape'][0]==18
  for cap in e['extension']['captures'].values():
   assert cap['causal'] and cap['mla'] and cap['split']==16 and cap['dtype']=='torch.bfloat16'
  count=0
  for row in rows(d/(phase+'_requests.csv')):
   r=refs[row['key']]
   assert all(r[k]==row[k] for k in ['band','prompt_id','input_sha','output_sha','n','length','end'])
   count+=1
  log.append(dict(phase=phase,job=e['job'],validated_requests=count,weights=e['weights'],draft=e['mtp'][0],code=e['source'],device=e['device']))
 write(d/'sessions.csv',log)
if __name__=='__main__':lineage(*map(Path,sys.argv[1:]))
