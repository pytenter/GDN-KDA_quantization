"""Select only strict oct starts. This worker does not open any A1 output."""
from pathlib import Path
from copy import copy
import torch
import grouped
from runner import dest,put,ids
from quality_taps import plan,Q,capture
from branches import Snapshot,clone,digest,audit_scores

def save_proposal(c,info):
 if 'record' not in c:return
 c['timer'][1].record()
 tag=c['record'];tokens=info.draft_token.reshape(-1).tolist()
 assert tokens[0]==tag['bonus'] and len(tokens)==tag['k']+1
 put(dest/(tag['name']+'.seal'),dict(tag,ids=tokens[1:],sha=ids(tokens[1:])))

def stage(worker,b,args,kw,c,apply,launch,key,i):
 r=b.reqs[0]
 pos=len(r.output_ids)
 if i==0:
  c['want']=dict(plan.get(key,{}));c['nudged']=0;c['align']=0
 c['force']=None;c['inspect']=False;c['gap_one']=False
 if not c['want']:return 3
 nxt=min(c['want']);assert pos<=nxt,(key,pos,nxt)
 gap=nxt-pos
 if gap>3 or (Q=='A' and gap):return 3
 if gap in (2,3):
  c['align']+=1
  return gap-1
 prefix=int(b.seq_lens[0]);assert prefix==len(r.origin_input_ids)+pos-1
 sha=ids(list(r.origin_input_ids)+list(r.output_ids))
 if not gap:
  p=c['want'].pop(pos)
  assert sha==p['prefix_sha'] and prefix==int(p['context']),(key,pos,sha)
 smoke=(pos==min(plan[key]))
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,smoke,16,32)
 base=clone(b);base.spec_info=clone(b.spec_info)
 anchor=int(r.output_ids[-1])
 assert int(base.spec_info.bonus_tokens.reshape(-1)[0])==anchor
 def branch(k,warm=False):
  apply(worker,k);snap.restore()
  trial=clone(base);trial.spec_info=clone(base.spec_info)
  trial.reqs=[copy(r)];trial.reqs[0].kv=copy(r.kv)
  tag=dict(name=f'{key}-{pos}-{k}',q=Q,key=key,anchor=pos,context=prefix,prefix_sha=sha,k=k,bonus=anchor,turn=i)
  c['inspect']=True
  if not gap and not warm:
   c.update(timer=[torch.cuda.Event(enable_timing=True) for _ in range(2)],record=tag)
   torch.cuda.synchronize();c['timer'][0].record()
  result=launch(worker,trial,*args,**kw)
  c.pop('record',None)
  n=int(result.accept_lens[0])
  emitted=result.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(result.new_seq_lens[0])==prefix+n
  checks=audit_scores(c,emitted,n,k+1)
  assert c['positions'].flatten().tolist()==list(range(prefix,prefix+k+1))
  qo,ptr,idx,append=grouped.METRICS[k+1]
  assert int(qo[1]-qo[0])==k+1 and int(ptr[1]-ptr[0])==prefix
  assert torch.equal(idx[int(ptr[0]):int(ptr[1])],snap.prefix_pages)
  assert torch.equal(append.flatten(),snap.suffix_pages[:k+1])
  assert result.p2['ext_split']==16
  chain=c['proposed'].reshape(-1)[1:].tolist()
  if not gap and not warm:
   put(dest/(tag['name']+'.check'),dict(**tag,**checks,accepted=n-1,emitted=emitted,proposal_sha=ids(chain),gpu_ms=c['timer'][0].elapsed_time(c['timer'][1]),graph=result.p2,checkpoint=snap.sha256,kv=snap.full_sha256,seed=digest(base.spec_info.hidden_states,base.spec_info.topk_index,base.spec_info.bonus_tokens)))
  return chain,n,emitted
 try:
  if gap==1:
   # Alignment only. To advance one position with a real k=1 verify, a
   # fully accepted provisional pair is rolled back and made to reject.
   # This never changes the 15-token probe, nor consumes an A1 token.
   chain,n,out=branch(1);c['align']+=1;c['gap_one']=True
   if n==2:
    assert out[0]==chain[0]
    c['nudged']+=1
    c['force']=c['proposed'].clone()
    c['force'].reshape(-1)[1]=(out[0]+1)%150000
   c['boundary_token']=out[0]
   return 1
  if not c.get('hot'):
   branch(15,True);c['hot']=True
  chain,n,out=branch(15)
  if smoke:
   for k in [1,3,5]:
    branch(k)
 finally:
  c['inspect']=False;c.pop('record',None)
  apply(worker,3);snap.restore();snap.check()
 put(dest/(f'{key}-{pos}.ok'),dict(restored=True,full=smoke,align=c['align'],forced_reject_for_alignment=c['nudged']))
 return 3

def committed(c,key,out):
 if c.get('gap_one'):
  assert int(out.accept_lens[0])==1 and int(out.next_token_ids.flatten()[0])==c['boundary_token']
 if Q=='A' and key in plan and not capture.closed:
  capture.append(key,True,int(out.accept_lens[0]))
 c['force']=None
