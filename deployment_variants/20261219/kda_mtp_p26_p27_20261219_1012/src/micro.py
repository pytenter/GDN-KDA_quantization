"""Real trajectory snapshots. Keep diagnostic copies out of wall graphs."""
import torch,os
from time import perf_counter_ns as now
from copy import copy
from branches import clone,digest,audit_scores,metrics,independent
from runner import read,put,mode,dest,ids
from snapshot import Snapshot
from telemetry import new_events,collect
import extend_route as ext
PLAN=read('frozen/micro.json')
def check_mla(snap,prefix,w,s):
 tap=ext.PROBES[w,s,'check']
 ptr=tap['ptr'].tolist();qo=tap['qo'].tolist()
 pages=tap['ind'][:prefix].long();tail=tap['tail'].long()
 pos=tap['positions'].tolist()
 assert ptr==[0,prefix] and qo==[0,w] and pos==list(range(prefix,prefix+w)),(ptr,qo,prefix,pos)
 assert torch.equal(pages,snap.prefix_pages.long()) and torch.equal(tail,snap.suffix_pages[:w])
 slots=torch.cat([pages,tail]);assert slots.unique().numel()==prefix+w
 q=tap['q'].view(w*16,576).float();h=tap['kb'].index_select(0,slots).view(-1,576).float()
 with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
  scores=(q@h.T)*tap['scale']
  scores.masked_fill_(torch.arange(len(h),device=q.device)[None,:]>(prefix+torch.arange(w*16,device=q.device)[:,None]//16),-torch.inf)
  y=torch.softmax(scores,-1)@h[:,:512]
 out=tap['out'].view_as(y).float()
 assert torch.isfinite(out).all() and torch.isfinite(y).all()
 result=dict(**metrics(y,out),query=digest(tap['q']),slots=digest(slots),kv=digest(h),prefix=prefix,qo=qo,physical=w,scale=tap['scale'])
 if s:
  lse=torch.logsumexp(tap['lse'],dim=-1)
  assert torch.isfinite(lse).all()
  result['lse_abs']=(lse-scores.logsumexp(-1)).abs().max().item()
 return result
def probe(worker,b,args,kw,c,apply,launch,key,turn):
 m=PLAN[key]
 if turn not in ([0] if mode=='cross' else m['turns']):return
 r=b.reqs[0];prefix=int(b.seq_lens[0]);pos=len(r.output_ids)
 assert prefix==len(r.origin_input_ids)+pos-1
 if mode!='cross':assert pos==m['starts'][m['turns'].index(turn)]
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,True,16,32)
 base=clone(b);base.spec_info=clone(b.spec_info)
 z=dict(key=key,turn=turn,anchor=pos,prefix=prefix,plan=m,snapshot=snap.sha256,sha=ids(list(r.origin_input_ids)+list(r.output_ids)),rows=[],done=False)
 def run(k,s,t,rep=-1,force=None):
  c.update(variant=(s,t),inspect=t=='check',clock=new_events() if t=='event' else None,force=force)
  apply(worker,k);snap.restore()
  x=clone(base);x.spec_info=clone(base.spec_info);x.reqs=[copy(r)];x.reqs[0].kv=copy(r.kv)
  torch.cuda.synchronize();a=now()
  if c['clock']:c['clock']['whole'][0].record()
  res=launch(worker,x,*args,**kw)
  if c['clock']:c['clock']['whole'][1].record()
  torch.cuda.synchronize();dt=now()-a
  n=int(res.accept_lens[0]);emitted=res.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(res.new_seq_lens[0])==prefix+n and res.p2['ext_split']==s
  row=dict(k=k,s=s,kind=t,rep=rep,wall_ns=dt,n=n,emitted=emitted,next_top1=int(res.next_draft_input.topk_index.flatten()[0]))
  if t=='check':
   row.update(audit_scores(c,emitted,n,k+1))
   row.update(mla=check_mla(snap,prefix,k+1,s),state=digest(snap.cache.temporal[:,snap.slot],*[y[:,snap.slot] for y in snap.cache.conv]),next_logits=digest(c['after'][n-1]),target_kv=digest(*[v[snap.suffix_pages[:n]] for v in snap.kv_buffers[:-2]]),draft_kv=digest(snap.kv_buffers[-2][snap.suffix_pages[:n]]),chain=c['proposed'].reshape(-1).tolist(),residual=independent(snap,n))
   assert row['residual']['rel_l2']<1e-4
  if t=='event':row.update(gpu=collect(c['clock']),inner=ext.events(k+1,s))
  if rep>=0:z['rows'].append(row)
  return row
 try:
  first=run(3,0,'check',0)
  if mode=='locate':
   for rep in range(4):
    for t in ('event','wall'):run(3,0,t,rep)
  else:
   from paired import study
   study(run,c,z,first)
  end=run(3,0,'check',99)
  assert all(first[n]==end[n] for n in ('score_sha','emitted','state','draft_kv','target_kv','next_logits','mla'))
  z['peak']=torch.cuda.max_memory_allocated()
  snap.restore();snap.check();z['done']=True
 finally:
  c.update(variant=(0,'wall'),clock=None,inspect=False,force=None)
  apply(worker,3);snap.restore()
  put(dest/f'{key}.{turn}.micro.json',z)
