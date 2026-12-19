"""One fresh k=3 trajectory. At designated starts only, execute isolated paired branches."""
from branches import clone,digest,independent,audit_scores,Snapshot
from runner import put,dest,ids,read,mode
from snapshot import output_limit
from telemetry import new_events,collect
from copy import copy
from time import perf_counter_ns as now
import torch,grouped

def recorded(on,check=False):
 s=on.seg
 on.rec_graph.replay()
 feats=s.values[0,:3,[0,1,2,3,4,6]]
 assert torch.equal(s.tokens.flatten()[:3],s.logits[:3].argmax(-1))
 if check:
  p=s.logits[:3].softmax(-1);two=p.topk(2).values
  u=s.logits[:3].topk(2).values
  ref=torch.stack([two[:,0],two[:,1],two[:,0]-two[:,1],u[:,0]-u[:,1],-torch.special.xlogy(p,p).sum(1),two[:,0].log()],1)
  err=(feats-ref).abs().max().item()
  assert err<5e-5,err
  return feats.tolist(),err
 return feats.tolist(),None

def step(worker,b,args,kw,c,on,launch,key,i,tag,past):
 r=b.reqs[0];pos=len(r.output_ids)
 if i==0:
  on.ref=read('private/reference/r1-'+key+'-A1.json')['ids']
  assert len(on.ref)==on.plan[key]['n']
  on.pick=set(on.plan[key]['positions'])
 if (tag=='smoke' and i in (0,4)) or (tag!='smoke' and pos in on.pick):
  trial(worker,b,args,kw,c,on,launch,key,i,tag,past)
 on.preset=3;on.adaptive=None;on.arm('Q')
 out=launch(worker,b,*args,**kw)
 on.preset=None
 if tag=='scan' or tag=='smoke':
  vals,err=recorded(on,tag=='smoke' or pos in on.pick)
  out.p2['short']=vals
  if err is not None:out.p2['max_err']=err
 return out

def trial(worker,b,args,kw,c,on,launch,key,i,tag,past):
 r=b.reqs[0];prefix=int(b.seq_lens[0]);pos=len(r.output_ids)
 assert prefix+1==pos+len(r.origin_input_ids)
 assert on.ref[:pos]==list(r.output_ids)
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,tag=='smoke' and i==0,16,32)
 seed=on.seed.clone()
 base=clone(b);base.spec_info=clone(b.spec_info)
 z=dict(key=key,turn=i,pos=pos,prefix=prefix,snapshot=snap.sha256,prefix_sha=ids(list(r.origin_input_ids)+list(r.output_ids)),full_hash=snap.full_sha256,branches=[],remaining=len(on.ref)-pos)
 def execute(code='Q',preset=None,kind='wall',rep=-1,choice=None):
  snap.restore()
  item=clone(base);item.spec_info=clone(base.spec_info);item.reqs=[copy(r)];item.reqs[0].kv=copy(r.kv)
  probe=kind=='profile';audit=kind=='check'
  on.seed=seed.clone();on.detail=probe;on.preset=preset;on.adaptive=choice
  clock=new_events() if probe else None
  c.update(force=None,inspect=audit,clock=clock)
  on.apply(worker,2)
  torch.cuda.synchronize()
  if clock:clock['whole'][0].record()
  t=now()
  on.arm(code);out=launch(worker,item,*args,**kw)
  if clock:clock['whole'][1].record()
  torch.cuda.synchronize();dt=now()-t
  k=out.p2['k'];n=int(out.accept_lens[0]);raw=out.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(out.new_seq_lens[0])==prefix+n
  assert out.p2['w']==k+1 and out.p2['ext_split']==16 and out.p2['fold']==1
  shown,end=output_limit(raw,4096-pos,{156895})
  assert shown==on.ref[pos:pos+len(shown)]
  row=dict(code=code,preset=preset,k=k,n=n,L=n-1,N=len(shown),end=end,wall_ns=dt,raw_hash=ids(raw),actions=out.p2.get('actions',[]),kind=kind,rep=rep,choice=choice)
  z['branches'].append(row)
  if clock:
   row.update(switch_ns=on.switch,gpu=collect(clock))
  if audit:
   row.update(audit_scores(c,raw,n,k+1))
   assert c['positions'].flatten().tolist()==list(range(prefix,prefix+k+1))
   qo,ptr,idx,append=grouped.METRICS[k+1]
   assert int(qo[1]-qo[0])==k+1 and int(ptr[1]-ptr[0])==prefix
   assert torch.equal(idx[int(ptr[0]):int(ptr[1])],snap.prefix_pages)
   assert torch.equal(append.flatten(),snap.suffix_pages[:k+1])
   cc=snap.cache;si=snap.slot
   row.update(chain=[digest(c['proposed'].flatten()[:j+1]) for j in range(1,k+1)],state=digest(cc.temporal[:,si]),conv=digest(*[x[:,si] for x in cc.conv]),
    target_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[:-2]]),
    draft_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[-2:]]),
    next_seed=digest(out.next_draft_input.hidden_states,out.next_draft_input.topk_index,on.seed),
    ref=independent(snap,n))
   assert row['ref']['rel_l2']<1e-4
   row.pop('target')
   if code=='Q':
    assert torch.equal(on.seg.tokens.flatten()[:k],on.seg.logits[:k].argmax(-1))
    if k==3:row['short'],row['max_err']=recorded(on,True)
  return row
 same_fields='k n N raw_hash'.split()
 def same(x,y,fields=same_fields):
  diff=[a for a in fields if x[a]!=y[a]]
  assert not diff,(key,pos,diff,x['code'],y['code'])
 try:
  if mode=='trace32':
   tests={}
   for k in (1,2,3):
    native=execute(str(k),kind='check')
    tests[k]=execute('Q',k,'check')
    same(tests[k],native,same_fields+'chain state conv target_kv draft_kv next_seed score_sha'.split())
   z['nested']=all(tests[k]['chain']==tests[3]['chain'][:k] and tests[k]['L']==min(tests[3]['L'],k) for k in (1,2))
   # Check deterministic graph replay before timing. Warm up event instrumentation separately.
   for k in (1,2,3):
    same(tests[k],execute('Q',k,'profile'))
   same(tests[2],execute('2',kind='profile'))
   if tag!='smoke':
    for rep in range(3):
     order=[1,2,3];offset=(i+rep)%3;order=order[offset:]+order[:offset]
     if (pos+i)%2:order.reverse()
     order.insert((pos+rep)%4,0)
     for k in order:
      row=execute('Q',k,'wall',rep) if k else execute('2',kind='native',rep=rep)
      same(tests[k or 2],row)
  else:
   from decision import paired
   paired(on,z,execute,same,past,tag)
  z['ok']=True
 finally:
  snap.restore();snap.check();on.seed=seed;on.detail=False;on.preset=None;on.adaptive=None
  c.update(force=None,inspect=False,clock=None)
  put(dest/f'{tag}-{key}-{pos}.json',z)
