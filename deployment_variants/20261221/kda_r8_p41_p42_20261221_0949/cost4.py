"""P4.2 synchronized branches on a single matched KDA snapshot. No labels in selection."""
from branches import clone,digest,independent,audit_scores,Snapshot
from quality_taps import plan
from runner import put,dest,ids
from copy import copy
from time import perf_counter_ns as now
import torch,grouped
def stage(worker,b,args,kw,c,on,launch,key,i):
 r=b.reqs[0];pos=len(r.output_ids)
 if i==0:c.update(want=dict(plan[key]),align=0,nudged=0)
 c.update(force=None,inspect=False,gap_one=False)
 if not c['want']:return 3
 gap=min(c['want'])-pos
 assert gap>=0
 if gap>3:return 3
 if gap in (2,3):
  c['align']+=1;return gap-1
 prefix=int(b.seq_lens[0])
 assert prefix+1==pos+len(r.origin_input_ids)
 smoke=pos==min(plan[key])
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,smoke,16,32)
 seed=on.seed.clone()
 base=clone(b);base.spec_info=clone(b.spec_info)
 h=ids(list(r.origin_input_ids)+list(r.output_ids))
 def execute(code,preset=None,probe=False,audit=False,flip=False):
  snap.restore()
  item=clone(base);item.spec_info=clone(base.spec_info);item.reqs=[copy(r)];item.reqs[0].kv=copy(r.kv)
  on.seed=seed.clone();on.detail=probe;on.preset=preset
  c.update(force=None,inspect=audit)
  on.apply(worker,2)
  if flip:on.seg.values[:,1:].fill_(.999999)
  torch.cuda.synchronize();t=now()
  on.arm(code);out=launch(worker,item,*args,**kw)
  torch.cuda.synchronize();dt=now()-t
  k=out.p2['k'];n=int(out.accept_lens[0]);raw=out.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(out.new_seq_lens[0])==prefix+n
  assert out.p2['w']==out.p2['rows']==out.p2['ext_w']==k+1 and out.p2['ext_split']==16 and out.p2['fold']==1
  acts=out.p2.get('actions',[])
  if code=='C':
   assert len(acts)==k-1 and acts[-1][-1]==k
  if code=='Q':assert preset==k and not acts
  v=dict(k=k,n=n,L=n-1,wall_ns=dt,raw_hash=ids(raw),actions=acts,graph=out.p2['graph'],width=k+1)
  if probe:v.update(parts=on.timings(),switch_ns=on.switch)
  if audit:
   v.update(audit_scores(c,raw,n,k+1))
   assert c['positions'].flatten().tolist()==list(range(prefix,prefix+k+1))
   qo,ptr,idx,append=grouped.METRICS[k+1]
   assert int(qo[1]-qo[0])==k+1 and int(ptr[1]-ptr[0])==prefix
   assert torch.equal(idx[int(ptr[0]):int(ptr[1])],snap.prefix_pages)
   assert torch.equal(append.flatten(),snap.suffix_pages[:k+1])
   cc=snap.cache;si=snap.slot
   v.update(chain=ids(c['proposed'].flatten()[1:].tolist()),state=digest(cc.temporal[:,si]),conv=digest(*[x[:,si] for x in cc.conv]),
    target_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[:-2]]),
    draft_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[-2:]]),
    next_seed=digest(out.next_draft_input.hidden_states,out.next_draft_input.topk_index,on.seed),
    ref=independent(snap,n))
   assert v['ref']['rel_l2']<1e-4
   if code in ('C','Q'):
    s=on.seg
    assert torch.equal(s.tokens.flatten()[:k],s.logits[:k].argmax(-1))
    if code=='C':
     m=len(acts);p=s.logits[:m].softmax(-1).amax(-1)
     v['seen']=s.values[0,:m,0].tolist()
     v['p_err']=(s.values[0,:m,0]-p).abs().max().item()
     assert v['p_err']<1e-5
  return v
 def same(a,b,audit=False):
  fields='k n raw_hash width graph'.split()
  if audit:fields+=' chain score_sha state conv target_kv draft_kv next_seed'.split()
  diff=[x for x in fields if a[x]!=b[x]]
  assert not diff,(diff,key,pos)
 try:
  if gap==1:
   z=execute('1',audit=True)
   c['align']+=1;c['gap_one']=True
   if z['n']==2:
    c['nudged']+=1
    c['force']=c['proposed'].clone()
    c['force'].reshape(-1)[1]=(z['target'][0]+1)%150000
   c['boundary_token']=z['target'][0]
   return 1
  p=c['want'].pop(pos)
  assert h==p['prefix_sha'] and prefix==int(p['context'])
  z=dict(key=key,anchor=pos,prefix=prefix,prefix_sha=h,turn=i,snapshot=snap.sha256,seed=digest(seed),kv=snap.full_sha256,
         align=c['align'],nudged=c['nudged'],variants={},wall=[])
  native=execute('3',audit=True)
  fixed=execute('Q',3,audit=True);same(native,fixed,True)
  z['fixed']=fixed
  tags=['C0','C1','C2','C3']
  offset=(i+pos)%4
  for j,tag in enumerate(tags[offset:]+tags[:offset]):
   on.choose(key,tag)
   assert on.bound[:2]==(key,tag)
   actual=execute('C',probe=True,audit=True)
   k=actual['k'];preset=execute('Q',k,audit=True)
   same(actual,preset,True)
   if smoke:
    neg=execute('C',audit=True,flip=True)
    same(actual,neg,True)
    assert neg['actions']==actual['actions']
   actual.update(bound=on.bound,segments=list(range(1,k+1)),negative=smoke)
   z['variants'][tag]=dict(live=actual,preset=preset)
   order=['live','preset','fixed']
   for rep in range(3):
    a=(pos+j+rep)%3
    for step in order[a:]+order[:a]:
     v=execute('C') if step=='live' else execute('Q',k if step=='preset' else 3)
     same(fixed if step=='fixed' else actual,v)
     assert v['actions']==(actual['actions'] if step=='live' else [])
     z['wall'].append(dict(v,method=tag,step=step,rep=rep+1))
 finally:
  on.seed=seed;on.detail=False;on.preset=None;on.code=None
  c['inspect']=False;on.apply(worker,3);snap.restore();snap.check()
 z['restored']=True
 put(dest/f'{key}-{pos}.cost',z)
 return 3
