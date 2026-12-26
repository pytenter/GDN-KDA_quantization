"""Qualification branches. No time readings from this module enter a throughput."""
import os
from copy import copy
from hashlib import sha256
from plan import write
import attention
from paired_deep import Snapshot
def attach(eagle,torch,root,control,forward,seeds,depths,cfg,guard,state_hash):
 counts={}
 def clone(x):
  y=copy(x)
  for n,v in vars(x).items():
   if torch.is_tensor(v):setattr(y,n,v.clone())
  return y
 def run(worker,batch,*args,**kw):
  if len(batch.reqs)!=1 or not batch.forward_mode.is_decode():return forward(worker,batch,*args,**kw)
  req=batch.reqs[0];rid=req.rid
  if not rid.startswith('early:') or ':warm-' in rid or ':linearTau11:' not in rid:return forward(worker,batch,*args,**kw)
  _,g,key,src,rep=rid.split(':')
  t=counts.get(rid,0);counts[rid]=t+1
  if t not in (0,2,6):return forward(worker,batch,*args,**kw)
  guard(worker,batch)
  pos=int(batch.seq_lens[0]);snap=Snapshot(torch,worker,batch,pos,attention.LAYERS,control['extend'][4]['layer'],t==0,16,32)
  anchor=seeds[rid].clone();b0=clone(batch);b0.spec_info=clone(batch.spec_info)
  initial=state_hash(worker,batch)
  def branch(method,k=None):
   b=clone(b0);b.spec_info=clone(b0.spec_info);b.reqs=[copy(req)]
   bid=f'early:{g}:fork-{key}:{method}:0';b.reqs[0].rid=bid
   seeds[bid]=anchor.clone()
   control['apply'](worker,15);snap.restore();control['branch_k']=k
   result=forward(worker,b,*args,**kw)
   control.pop('branch_k')
   r=result.early_record;w=r['k']+1;n=int(result.accept_lens[0])
   out=result.next_token_ids.reshape(-1)[:n].tolist()
   assert n==len(r['raw_emitted']) and out==r['raw_emitted'] and r['graph']
   assert r['verify_width']==w and r['verify_positions'][0]==pos
   for bound in (control['extend'][w],control['targets'][w]):
    assert bound['qo'].tolist()==[0,w] and bound['kv'].tolist()==[0,pos]
    assert torch.equal(bound['indices'][:pos],snap.prefix_pages)
   d=dict(k=w-1,L=n-1,dec=r['decisions'],words=r['raw_words'],applied=r['actions'],p=r['p1b'],cand=r['candidates'],out=out,ring=r['ring_after'],state=state_hash(worker,b),bursts=r['bursts'],seed=sha256(seeds[bid].contiguous().view(torch.uint8).cpu().numpy()).hexdigest())
   seeds.pop(bid);depths.pop(bid,None)
   return d
  F=branch('force15');A=branch('linearTau11')
  k=A['k'];assert k==F['applied'][-1] and A['words']==F['words'] and A['applied']==F['applied']
  C=branch('shuffled',k)
  assert all(A[x]==C[x] for x in A)
  depths_used=[]
  for z in [A,C]+[branch('shuffled',j) for j in ([2,3,4,5,8,12,15] if t==0 else [2,7,14])]:
   j=z['k'];assert 2<=j<=15 and z['dec']==list(range(1,j)) and z['bursts']==[1]*(j-1)
   assert z['cand']==F['cand'][:j+1] and z['L']==min(j,F['L']) and z['out']==F['out'][:z['L']+1]
   assert z['p'][:j-1]==F['p'][:j-1]
   depths_used.append(j)
  snap.restore();snap.check();seeds[rid]=anchor
  for dst,src0 in [(batch,b0),(batch.spec_info,b0.spec_info)]:
   for n,v in vars(src0).items():
    if torch.is_tensor(v):getattr(dst,n).copy_(v)
  assert state_hash(worker,batch)==initial
  rec=dict(unit=key,group=g,turn=t,position=pos,L15=F['L'],k=k,widths=[j+1 for j in depths_used],raw=F['words'],candidate_prefix=True,accepted=True,matched_controls=True,restored=True,history=True)
  result=forward(worker,batch,*args,**kw)
  r=result.early_record
  assert r['candidates']==A['cand'] and r['raw_words']==A['words'] and r['raw_emitted']==A['out']
  write(root/f'branch_{key}_{t}.json',rec)
  return result
 eagle.EAGLEWorkerV2.forward_batch_generation=run
