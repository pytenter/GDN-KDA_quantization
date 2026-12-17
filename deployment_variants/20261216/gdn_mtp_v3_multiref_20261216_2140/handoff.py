"""Record only verified stages, host-independent resource use, and an explicit continuation trail."""
from common import *
from panel_stats import inputs
def summarize():
 logs=[json.loads(s)for s in (X/'events.jsonl').read_text().splitlines()if s.strip()]
 checked={e['name']:e for e in logs if e['event']=='checked'}
 samples=[];receipts=[];used=set()
 for f,c in checked.items():
  p=X/'out'/f
  if not (p/'SEALED').exists():continue
  phase,d,rep=f.split('-');group=read(p/'manifest.json')
  ver=read(p/'complete.json')
  files=list((p/'requests').glob('*.json'));assert len(files)==ver['requests']==c['n']
  t=sum(read(fp)['seconds']for fp in files)
  start=[x['utc']for x in logs if x['event']=='launch'and x['name']==f]
  end=[x['utc']for x in logs if x['event']=='exit'and x['name']==f]
  sec=(end[-1]-start[-1])if end and start else None
  if phase=='qualify':
   # Qualification ran before the driver. Duration reconstructed from tmux session creation to the first completed receipt check.
   sec=min(x['utc']for x in logs if x['event']=='checked'and x['name']==f)-1797432965
  samples.append(dict(job=f,gpu=d,requests=len(files),starts=c['blocks'],elapsed=sec,clock='tmux_to_first_check_approx'if phase=='qualify'else'process_to_wait_observation',request_seconds=t,other_seconds=sec-t if sec else None,peak_mib=read(p/'memory.json')['peak_mib']))
  for fp in files:
   v=read(fp);tag=phase,d,v['key'],v['method'],v['repeat']
   assert tag not in used;used.add(tag)
   receipts.append(dict(job=f,key=v['key'],method=v['method'],repeat=rep,input_hash=v['input_sha256'],output_hash=v['output_sha256'],input_length=v['input_tokens'],output_length=v['output_tokens'],stop=v['finish']['type'],first=v['first_tokens'],start=v['start'],first_packet=v['first_packet'],end=v['end'],rounds=v.get('rounds'),nonemitting=v.get('non_emitting_rounds'),request_hash=sha(fp.read_bytes()),rounds_hash=v.get('rounds_sha256')))
 save('budget_wall',samples);save('receipt_index',receipts)
 store(Y/'phase_status.json',dict(jobs=checked,failed_before_qualification=[dict(reason='frozen forced graph missing',gpu=2,rc=137,approx_s=259),dict(reason='duplicate QA labels across GPUs before adding device key',gpu=0,reruns=0)],failure_count=sum(e['event']=='exception'for e in logs),hours_excl_first_failure=sum(x['elapsed']or 0 for x in samples)/3600,driver=logs[-1]['event']))
if __name__=='__main__':summarize()
