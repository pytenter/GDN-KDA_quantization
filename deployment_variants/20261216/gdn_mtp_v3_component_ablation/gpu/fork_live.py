"""Independent trials on a common V3 prefix, following cross_prefix.py and paired_deep.Snapshot."""
from copy import copy
from hashlib import sha256
from time import perf_counter_ns
from pathlib import Path
from prepare import ids_hash
from plan import write
import attention
from paired_deep import Snapshot
def attach(eagle,torch,root,control,forward,seeds,depths,methods):
 def clone(x):
  y=copy(x)
  for name,v in vars(x).items():
   if torch.is_tensor(v):setattr(y,name,v.clone())
  return y
 counts={}
 (root/'cross').mkdir(exist_ok=True)
 def run(worker,batch,*args,**kw):
  if len(batch.reqs)!=1 or not batch.forward_mode.is_decode():return forward(worker,batch,*args,**kw)
  req=batch.reqs[0];rid=req.rid
  if not rid.startswith('early:') or ':warm-' in rid:return forward(worker,batch,*args,**kw)
  _,g,key,src,rep=rid.split(':');assert src=='v3'
  turn=counts.get(rid,0);counts[rid]=turn+1
  if turn not in (3,8,16,32,64,128,256,512):return forward(worker,batch,*args,**kw)
  length=int(batch.seq_lens[0]);anchor=seeds[rid].clone()
  snap=Snapshot(torch,worker,batch,length,attention.LAYERS,control['extend'][4]['layer'],False,16,32)
  assert snap.initial_ring[2] or snap.initial_ring[0]+16<=32
  tag=ids_hash(list(req.origin_input_ids)+list(req.output_ids))
  records=[]
  for repeat in range(3):
   order=sorted(methods[g],key=lambda k:sha256(f'fork:{rid}:{turn}:{repeat}:{k}'.encode()).digest())
   for method in order:
    b=clone(batch);b.spec_info=clone(batch.spec_info);b.reqs=[copy(req)]
    sub=f'early:{g}:fork-{key}:{method}:0';b.reqs[0].rid=sub
    seeds[sub]=anchor.clone();control['apply'](worker,15);snap.restore()
    torch.cuda.synchronize();t=perf_counter_ns()
    result=forward(worker,b,*args,**kw)
    torch.cuda.synchronize();ns=perf_counter_ns()-t
    e=result.early_record;n=int(result.accept_lens[0]);out=result.next_token_ids.reshape(-1)[:n].tolist()
    assert e['verify_width']==e['k']+1 and int(result.new_seq_lens[0])==length+n and 1<=n<=e['k']+1
    records.append(dict(group=g,key=key,position=length,turn=turn,prefix=tag,snapshot=snap.sha256,method=method,repeat=repeat,t_ns=ns,k=e['k'],output=out,n=n,ring=snap.ring(),decisions=e['decisions'],actions=e['actions']))
    seeds.pop(sub,None);depths.pop(sub,None)
  snap.restore();snap.check();seeds[rid]=anchor
  write(root/'cross'/f'{key}-{turn}.json',records)
  return forward(worker,batch,*args,**kw)
 eagle.EAGLEWorkerV2.forward_batch_generation=run
