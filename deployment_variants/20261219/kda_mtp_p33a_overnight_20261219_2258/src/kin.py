"""Optional post-measure CUPTI traces. Keep trace files private. Extract interval lengths only."""
from runner import dest,put
import torch,json
def run(z,execute,same):
 from torch.profiler import profile,ProfilerActivity
 import decision
 # Diagnostic samples only, no events from the line trace.
 for rep,(arm,k) in enumerate([('A',2),('D',2),('A',3),('D',3)]):
  label='kin-'+str(z['turn'])+'-'+arm+str(k)
  out=dest/(label+'.trace')
  try:
   with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as pr:
    x=execute('Q',k if arm=='A' else None,'kin',rep,'EF2' if arm!='A' else None,arm,k)
   assert x['k']==k
   pr.export_chrome_trace(str(out))
   ev=json.loads(out.read_bytes())['traceEvents']
   marker=[e for e in ev if e.get('name')=='KDA_MAIN' and e.get('cat')=='user_annotation'][0]
   start=marker['ts'];stop=start+marker['dur']
   items=sorted((float(e['ts']-start),float(e['dur']),e['cat'],e['name'][:100]) for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and start<=e['ts']<stop and 'dur' in e)
   cpu=[(e['ts']-start,e['dur'],e['name']) for e in ev if e.get('cat')=='cuda_runtime' and start<=e['ts']<stop and 'dur' in e and any(j in e['name'] for j in ['Synchronize','GraphLaunch','Memcpy'])]
   assert items
   put(dest/(label+'.json'),dict(events=items,host=cpu,wall=marker['dur'],arm=arm,k=k,turn=z['turn']))
  except (IndexError,ValueError,RuntimeError,AssertionError) as exc:
   put(dest/(label+'.fail'),dict(error=type(exc).__name__,reason=str(exc)[:150]));return
