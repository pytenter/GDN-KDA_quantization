"""Capture the independent logits branch only outside the wall clock."""
import torch
from copy import copy
from time import perf_counter_ns
from runner import put,read,dest,ids
from branches import clone,digest,independent
from telemetry import new_events,collect as event_report
def collect(worker,b,args,kw,c,apply,launch,base,snap,r,chain,n,key,pos,smoke):
 name=f'{key}-{pos}'
 assert ids(chain)==read(dest/(name+'-15.seal'))['sha']
 start=c['start_score'].reshape(-1).clone()
 def trial(k,kind):
  c['inspect']=kind=='feature';c['features']=kind=='feature'
  apply(worker,k);snap.restore()
  t=clone(base);t.spec_info=clone(base.spec_info);t.reqs=[copy(r)];t.reqs[0].kv=copy(r.kv)
  e=new_events() if kind=='events' else None;c['clock']=e
  torch.cuda.synchronize();t0=perf_counter_ns()
  if e:e['whole'][0].record()
  result=launch(worker,t,*args,**kw)
  if e:e['whole'][1].record()
  torch.cuda.synchronize();dt=perf_counter_ns()-t0
  c['clock']=None
  u=min(k,n-1)+1
  assert int(result.accept_lens[0])==u and int(result.new_seq_lens[0])==snap.prefix+u
  assert result.p2['ext_split']==16 and result.p2['w']==k+1
  return dt,event_report(e) if e else None,result
 try:
  _,_,o=trial(15,'feature')
  assert c['feature_chain'].flatten()[1:].tolist()==chain
  logits=torch.cat((start[None],c['draft_logits']),0).float().contiguous()
  assert len(logits)==15 and torch.isfinite(logits).all()
  assert logits.argmax(-1).tolist()==chain
  prob=logits.softmax(-1).amax(-1).tolist()
  ref=independent(snap,n)
  assert ref['rel_l2']<1e-4
  timing={k:[] for k in range(1,16)}
  order=list(range(1,16));p=pos%15;order=order[p:]+order[:p]
  for seq in (order,order[::-1],order[5:]+order[:5]):
   for k in seq:
    dt,_,_=trial(k,'wall');timing[k].append(dt)
  events={k:trial(k,'events')[1] for k in order}
  put(dest/(name+'.inc'),dict(key=key,anchor=pos,chain=ids(chain),state=snap.sha256,seed=digest(start),
       L=n-1,prob=prob,labels=[int(j<n) for j in range(1,16)],timing=timing,events=events,ref=ref,
       schedule=order,k1_to_15=True))
 finally:
  c['features']=False;c['inspect']=False;c['clock']=None
  apply(worker,3);snap.restore();snap.check()
