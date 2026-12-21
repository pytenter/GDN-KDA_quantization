"""Paired transactional tests. Only used outside measured live requests."""
from branches import clone,digest,independent,audit_scores,Snapshot
from runner import put,dest,ids
import torch,grouped
from copy import copy
from time import perf_counter_ns as now
def trial(worker,b,args,kw,c,on,launch,key,i,tag):
 r=b.reqs[0];prefix=int(b.seq_lens[0]);pos=len(r.output_ids)
 assert prefix+1==pos+len(r.origin_input_ids)
 audit=tag=='audit'
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,audit and i==0,16,32)
 seed=on.seed.clone()
 base=clone(b);base.spec_info=clone(b.spec_info)
 z=dict(key=key,turn=i,pos=pos,prefix=prefix,snapshot=snap.sha256,prefix_sha=ids(list(r.origin_input_ids)+list(r.output_ids)),full_hash=snap.full_sha256,branches=[])
 def execute(code,preset=None,force=None,probe=False):
  snap.restore()
  item=clone(base);item.spec_info=clone(base.spec_info);item.reqs=[copy(r)];item.reqs[0].kv=copy(r.kv)
  on.audit=True;c['seed_audit']=seed.clone()
  on.seed=seed.clone();on.detail=probe;on.preset=preset
  c.update(force=force,inspect=audit)
  # Start with the same runner state. Native depth switch + online readback are timed.
  on.apply(worker,2)
  torch.cuda.synchronize();t=now()
  on.arm(code);out=launch(worker,item,*args,**kw)
  torch.cuda.synchronize();dt=now()-t
  k=out.p2['k'];n=int(out.accept_lens[0]);raw=out.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(out.new_seq_lens[0])==prefix+n
  row=dict(code=code,preset=preset,k=k,n=n,L=n-1,wall_ns=dt,raw_hash=ids(raw),actions=out.p2.get('actions',[]))
  z['branches'].append(row)
  if probe:row.update(parts=on.timings(),switch_ns=on.switch)
  if audit:
   row.update(audit_scores(c,raw,n,k+1))
   assert c['positions'].flatten().tolist()==list(range(prefix,prefix+k+1))
   qo,ptr,idx,append=grouped.METRICS[k+1]
   assert int(qo[1]-qo[0])==k+1 and int(ptr[1]-ptr[0])==prefix
   assert torch.equal(idx[int(ptr[0]):int(ptr[1])],snap.prefix_pages)
   assert torch.equal(append.flatten(),snap.suffix_pages[:k+1])
   cc=snap.cache;si=snap.slot
   row.update(chain=digest(c['proposed']),state=digest(cc.temporal[:,si]),conv=digest(*[x[:,si] for x in cc.conv]),
    target_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[:-2]]),
    draft_kv=digest(*[x[snap.suffix_pages[:n]] for x in snap.kv_buffers[-2:]]),
    next_seed=digest(out.next_draft_input.hidden_states,out.next_draft_input.topk_index,on.seed),
    ref=independent(snap,n))
   assert row['ref']['rel_l2']<1e-4
   if not code.isdigit() and force is None:
    s=on.seg;assert torch.equal(s.tokens.flatten()[:k],s.logits[:k].argmax(-1))
    if not preset:
     from online_paper import audit as recheck
     recheck(on,code,row)
  return row
 def same(one,two,fields):
  diff=[a for a in fields if one[a]!=two[a]]
  assert not diff,(diff,one['code'],two['code'])
 common='n raw_hash state conv target_kv draft_kv next_seed'.split()
 try:
  if audit:
   native={}
   for k in range(1,16):
    native[k]=execute(str(k));other=execute('Q',k)
    same(native[k],other,common+['chain','score_sha'])
   for a in ('C','dv','svip','specpp'):
    row=execute(a)
    if row['k'] not in native:native[row['k']]=execute(str(row['k']))
    same(native[row['k']],row,common+['chain','score_sha'])
   if i==0:
    # Construct a greedy chain with the real target, then force negative suffixes.
    full=execute('Q',4);valid=c['proposed'].clone().flatten()
    for j in range(1,5):
     valid[j]=full['target'][j-1];full=execute('Q',4,valid)
    assert full['n']==5
    for j in (1,3):
     bad=valid.clone();bad[j]=(bad[j]+1)%150000
     first=execute('Q',4,bad);assert first['n']==j
     bad[j+1:]=(bad[j+1:]+13)%150000
     second=execute('Q',4,bad);same(first,second,common)
    z['negative']=[1,3,5]
  else:
   for a in 'CDEF':
    profile=execute(a,probe=True);k=profile['k']
    for rep in range(3):
     for step in (['live','preset','native','fixed2'] if (rep+i)%2==0 else ['fixed2','native','preset','live']):
      row=execute(a if step in ('live','preset') else str(k) if step=='native' else '2',k if step=='preset' else None)
      row.update(method=a,rep=rep,step=step)
      if step!='fixed2':same(profile,row,['k','n','raw_hash'])
  z['ok']=True
 finally:
  snap.restore();snap.check();on.audit=False;on.seed=seed;on.detail=False;on.preset=None
  c.update(force=None,inspect=False)
  put(dest/f'{tag}-{key}-{i}.json',z)
