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
  import ledger
  on.vec=[]
  on.pick=set(on.plan[key]['positions']) if ledger.replay else set()
  on.pick={p for p in on.pick if len(on.ref)-p>4}
 import ledger
 name=ledger.block()+'-'+key+'-'+str(pos)
 if (tag=='smoke' and (i in (0,4,13) or (ledger.align and i<=2))) or (tag!='smoke' and pos in on.pick and not ledger.sealed('replay',name,True)):
  trial(worker,b,args,kw,c,on,launch,key,i,tag,past)
 on.want_t=True;on.sampling=ledger.collect or ledger.align
 on.arm_id='A';on.forced=None;on.preset=3;on.adaptive=None;on.arm('Q')
 out=launch(worker,b,*args,**kw)
 on.preset=None;on.sampling=False
 if ledger.collect and i+1==on.plan[key]['count']:
  torch.save(torch.stack(on.vec).cpu(),dest/(key+'.pt'))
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
 import ledger,hidden33
 seed=on.seed.clone();tsrc=on.tbuf.clone();orig_source=getattr(on,'source',None)
 base=clone(b);base.spec_info=clone(b.spec_info)
 z=dict(key=key,turn=i,pos=pos,prefix=prefix,snapshot=snap.sha256,prefix_sha=ids(list(r.origin_input_ids)+list(r.output_ids)),full_hash=snap.full_sha256,branches=[],remaining=len(on.ref)-pos)
 def execute(code='Q',preset=None,kind='wall',rep=-1,choice=None,arm='A',forcek=None,override=None):
  assert not on.pending and on.saved is None and on.forced is None and on.preset is None
  snap.restore()
  on.tbuf.copy_(tsrc);on.source=orig_source
  on.sampling=audit_before=kind=='check' and preset in (2,3)
  on.want_t=ledger.align or hidden33.use_t(choice or '')
  item=clone(base);item.spec_info=clone(base.spec_info);item.reqs=[copy(r)];item.reqs[0].kv=copy(r.kv)
  probe=False;audit=kind=='check'
  from line import Line
  tr=Line() if kind=='line' else None
  assert forcek is None and override is None
  on.arm_id=arm;on.forced=forcek
  on.seed=seed.clone();on.detail=probe;on.preset=preset;on.adaptive=choice
  clock=new_events() if probe else None
  c.update(force=override,inspect=audit,clock=clock,line=tr)
  on.apply(worker,2)
  torch.cuda.synchronize()
  if clock:clock['whole'][0].record()
  if tr:tr.mark('start')
  if kind=='kin':
   ctx=torch.profiler.record_function('KDA_MAIN');ctx.__enter__()
  t=now()
  on.arm(code);out=launch(worker,item,*args,**kw)
  if clock:clock['whole'][1].record()
  if tr:tr.mark('finished')
  torch.cuda.synchronize();dt=now()-t
  if kind=='kin':ctx.__exit__(None,None,None)
  c['line']=None
  k=out.p2['k'];n=int(out.accept_lens[0]);raw=out.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(out.new_seq_lens[0])==prefix+n
  assert out.p2['w']==k+1 and out.p2['ext_split']==16 and out.p2['fold']==1
  shown,end=output_limit(raw,4096-pos,{156895})
  assert shown==on.ref[pos:pos+len(shown)]
  row=dict(code=code,preset=preset,k=k,n=n,L=n-1,N=len(shown),end=end,wall_ns=dt,raw_hash=ids(raw),actions=out.p2.get('actions',[]),kind=kind,rep=rep,choice=choice)
  row.update(launched=out.p2['target_launch'],gate=out.p2.get('decision_at'),arm=arm,forced=forcek,width=out.p2['w'],ext=out.p2['ext_w'])
  from joint_check import unpack
  acts=row['actions']
  log=on.seg.values[0,:acts[-1][0]].tolist() if acts else []
  row['obs'],row['values']=unpack(log,acts)
  if choice and choice.endswith(('_H1','_H2')):row['obs']=[]
  if audit_before:
   row.update(feature_sha=digest(*on.before_feature))
   if ledger.align:row.update(alignment=out.p2['hidden'])
  elif audit and choice and '_' in choice:
   from inference33 import cpu_audit
   row['head_error']=cpu_audit(on,choice,tsrc,row)
  on.sampling=False
  on.preset=None;on.adaptive=None;on.arm_id='A';on.stagepoint='';on.forced=None
  if tr:
   row['timeline']=tr.result(on.graphline[choice[1:]+'_2'][1] if choice and arm!='C' else None)
   assert 'launch' in row['timeline']['host_us']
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
   row.pop('target');row['accepted_logits']=digest(c['scores'][:n])
   if code=='Q':
    assert torch.equal(on.seg.tokens.flatten()[:k],on.seg.logits[:k].argmax(-1))
    if k==3:row['short'],row['max_err']=recorded(on,True)
  return row
 same_fields='k n N raw_hash'.split()
 def same(x,y,fields=same_fields):
  diff=[a for a in fields if x[a]!=y[a]]
  assert not diff,(key,pos,diff,x['code'],y['code'])
 try:
  from arms import experiment
  experiment(on,z,execute,same,past,tag,c)
  z['ok']=True
 finally:
  snap.restore();snap.check();on.seed=seed;on.tbuf.copy_(tsrc);on.source=orig_source;on.want_t=True;on.sampling=False;on.detail=False;on.preset=None;on.adaptive=None
  c.update(force=None,inspect=False,clock=None,line=None)
  put(dest/f'{tag}-{key}-{pos}.json',z)
 if tag=='opt' and ledger.replay:
  ledger.seal('replay',ledger.block()+'-'+key+'-'+str(pos),z)
