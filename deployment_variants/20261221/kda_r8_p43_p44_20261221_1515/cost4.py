"""P4.2 synchronized branches on a single matched KDA snapshot. No labels in selection."""
from branches import clone,digest,independent,audit_scores,Snapshot
from quality_taps import plan
from runner import put,dest,ids
from kda_r8_one_read import reference
from lib4 import os
from reference import METHODS,ARMS
import device43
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
 def execute(code,preset=None,probe=False,audit=False,flip=False,observe=None):
  snap.restore()
  item=clone(base);item.spec_info=clone(base.spec_info);item.reqs=[copy(r)];item.reqs[0].kv=copy(r.kv)
  on.seed=seed.clone();on.detail=False;on.preset=preset;on.charges=observe
  c["ev"]=[torch.cuda.Event(enable_timing=True) for _ in range(4)] if probe else None
  c.update(force=None,inspect=audit)
  on.apply(worker,3)
  on.keep=(code in ('C','Q') or audit)
  if flip:on.seg.values[:,:].fill_(.999999);on.seg.logits[:].fill_(-1.25)
  torch.cuda.synchronize();t=now()
  if probe:c["ev"][0].record()
  on.arm(code);out=launch(worker,item,*args,**kw)
  torch.cuda.synchronize();dt=now()-t
  k=out.p2['k'];n=int(out.accept_lens[0]);raw=out.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(out.new_seq_lens[0])==prefix+n
  assert out.p2['w']==out.p2['rows']==out.p2['ext_w']==k+1 and out.p2['ext_split']==16 and out.p2['fold']==1
  acts=out.p2.get('actions',[])
  assert out.p2['target_launch']==k+1
  if preset is not None:assert k==preset
  if observe is not None:assert [a[0] for a in acts]==observe
  v=dict(k=k,n=n,L=n-1,wall_ns=dt,raw_hash=ids(raw),actions=acts,graph=out.p2['graph'],width=k+1)
  if probe:
   ev=c['ev'];v['events']=[a.elapsed_time(b) for a,b in zip(ev,ev[1:])]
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
    valid_ring=digest(*[getattr(cc,'replayssm_'+name)[:,si,:,:n] for name in ('beta','rawk','rawv','g')]),ref=independent(snap,n))
   assert v['ref']['rel_l2']<1e-4
   if code in ('C','Q'):
    s=on.seg
    assert torch.equal(s.tokens.flatten()[:k],s.logits[:k].argmax(-1))
    if acts:
     m=acts[-1][0]
     if on.kind=='Q23':assert reference(s.values,on.head,on.price)==k
     pr=s.logits[:m].softmax(-1).amax(-1)
     v['seen']=s.values[0,:m,0].tolist()
     v['p_err']=(s.values[0,:m,0]-pr).abs().max().item()
     assert v['p_err']<1e-5
  return v
 def same(a,b,audit=False):
  fields='k n raw_hash width graph'.split()
  if audit:fields+=' chain score_sha state conv target_kv draft_kv next_seed valid_ring'.split()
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
  stage_id=os.environ['P4_STAGE'];price=stage_id=='price'
  on.kind=None;on.charges=None
  native={};refs=z['variants']
  for depth in (range(1,16) if price else [3]):
   native[depth]=execute(str(depth),audit=True)
   seg=execute('Q',depth,probe=True,audit=True)
   same(native[depth],seg,True)
   if price:refs[str(depth)]=seg
   else:
    refs['Native3']=native[3]
    refs['Segmented3']=seg
  z['fees']=[]
  if smoke:
   device43.bind(on,key,'D')
   for m,inc in [(0,0)]+[(x,b) for x in range(1,15) for b in [1,2] if x+b<15]:
    k=m+inc if m else 3
    obs=list(range(1,m+1));extra=m+inc if m else 1
    cases=[obs,obs+[extra]]
    if k not in native:native[k]=execute(str(k),audit=True)
    for tools in cases:
     v=execute('Q',k,audit=True,observe=tools);same(native[k],v,True)
    for rep in range(3):
     pair=[0,1] if (pos+rep+m+inc)%2==0 else [1,0]
     ts={}
     for side in pair:
      v=execute('Q',k,observe=cases[side]);same(native[k],v)
      ts[side]=v['wall_ns']
     z['fees'].append(dict(rep=rep+1,m=m,b=inc,k=k,order=pair[0],off=ts[0],on=ts[1]))
  if price:
   order=list(refs)
  else:
   on.choose(key,'C3')
   for arm in METHODS[2:]:
    on.kind=None
    if arm!='C3':device43.bind(on,key,arm)
    code='C' if arm=='C3' else 'Q'
    v=execute(code,audit=True,probe=True);k=v['k']
    if k not in native:native[k]=execute(str(k),audit=True)
    same(native[k],v,True)
    neg=execute(code,audit=True,flip=True)
    same(v,neg,True);assert neg['actions']==v['actions']
    v.update(bound=on.bound,negative=True)
    refs[arm]=v
    pr=execute('Q',k,audit=True)
    same(v,pr,True);refs['pre_'+arm]=pr
   order=list(refs)
  def run(name):
   on.kind=None
   if price:return execute('Q',int(name))
   if name=='Native3':return execute('3')
   if name=='C3':
    on.choose(key,'C3')
    return execute('C')
   if name=='Segmented3' or name.startswith('pre_'):return execute('Q',refs[name]['k'])
   device43.bind(on,key,name)
   return execute('Q')
  for step in order:same(refs[step],run(step))
  for rep in range(3):
   a=(pos+i+rep*5)%len(order)
   path=order[a:]+order[:a]
   if rep==1:path.reverse()
   for step in path:
    v=run(step);same(refs[step],v)
    assert v['actions']==refs[step]['actions']
    z['wall'].append(dict(v,step=step,rep=rep+1))
 finally:
  on.keep=True;on.seed=seed;on.detail=False;on.preset=None;on.code=None
  on.kind=None;on.charges=None;c['ev']=None
  c['inspect']=False;on.apply(worker,3);snap.restore();snap.check()
 z['restored']=True
 put(dest/f'{key}-{pos}.cost',z)
 return 3
