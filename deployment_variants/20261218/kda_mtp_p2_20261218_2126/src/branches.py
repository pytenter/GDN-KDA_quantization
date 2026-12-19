"""True single-worker branches. Every call restores both KV suffixes, the checkpoint and raw windows."""
from copy import copy
from time import perf_counter_ns as now
from hashlib import sha256
from collections import defaultdict
from runner import put,read,ids,dest,mode
from snapshot import Snapshot,output_limit
import torch,grouped
from pathlib import Path
from telemetry import new_events,collect,features
def clone(x):
 y=copy(x)
 for key,t in vars(x).items():
  if torch.is_tensor(t):setattr(y,key,t.clone())
 return y
def digest(*ts):
 h=sha256()
 for t in ts:
  if t is not None:h.update(t.reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
def metrics(x,y):
 d=x.float()-y.float()
 return dict(neq=int(torch.count_nonzero(d)),max_abs=d.abs().max().item(),rel_l2=(d.norm()/x.float().norm().clamp_min(1e-12)).item())
def independent(s,n):
 # Actual accepted raw inputs in KDA layout [layer, head, slot, dim].
 c=s.cache;i=s.slot;h=s.pre.clone()
 for t in range(n):
  k=c.replayssm_rawk[:,i,:,t].float(); k=k/torch.sqrt(k.square().sum(-1,keepdim=True)+1e-6)
  v=c.replayssm_rawv[:,i,:,t].float()
  g=c.replayssm_g[:,i,:,t].float();beta=c.replayssm_beta[:,i,:,t].float()
  h.mul_(g.exp().unsqueeze(-2))
  delta=(v-(h*k.unsqueeze(-2)).sum(-1))*beta.unsqueeze(-1)
  h.add_(delta.unsqueeze(-1)*k.unsqueeze(-2))
 return metrics(h,c.temporal[:,i])
def audit_scores(c,r,n,w):
 logits=c['scores'].reshape(w,-1)
 assert torch.isfinite(logits).all()
 pred=logits.argmax(1);top=logits.float().topk(2).values
 candidates=c['proposed'].flatten()
 matched=pred[:-1]==candidates[1:]
 l=int(matched.int().cumprod(0).sum())
 assert n==l+1 and r==pred[:n].tolist(),(n,l,r,pred.tolist())
 return dict(target=pred.tolist(),ties=(logits==logits.amax(1,keepdim=True)).sum(1).tolist(),margin=(top[:,0]-top[:,1]).tolist(),score_sha=digest(logits))
def order(index,rep):
 depth=list(range(1,16));i=(index+5*(rep-1))%15
 return (depth[i:]+depth[:i])[::(-1 if rep==2 else 1)]
def trial(worker,b,args,kw,c,apply,launch,key,turn,tag):
 if not tag.startswith(('test','rebuild','audit')):return
 r=b.reqs[0];prefix=int(b.seq_lens[0]);pos=prefix+1-len(r.origin_input_ids)
 assert pos==len(r.output_ids),(pos,len(r.output_ids))
 audit=mode in ('audit','confirm','inspect')
 if audit and turn not in (0,4,13):return
 if turn==0:
  c['mapped']=set();c['anchor_no']=0
  if not audit:
   c['ref']=read((Path('raw')/('r1-'+key+'-B03.json') if mode!='pilot' else Path('ops')/__import__('os').environ['REF_PILOT']/('p2:'+key+':3:audit.json')))['ids']
   c['ar']=read((Path('raw')/('r1-'+key+'-A1.json') if mode!='pilot' else Path('ops')/__import__('os').environ['AR_REF']/('p2:'+key+':0:test.json')))['ids']
   c['mapping']={}
 plan=[j for j in [0,32,64,128,256,512,1024,2048] if j<=pos and j not in c['mapped']]
 if not audit and not plan:return
 c['mapped'].update(plan)
 if not audit:
  assert list(r.output_ids)==c['ref'][:pos]
  for j in plan:c['mapping'][str(j)]=pos
  put(dest/(key+'.mapping.json'),c['mapping'])
  future=c['ar'][pos:];near=len(future)<=16
  candidates=sorted(set(v for v in [pos]+[int(a) for a in c['mapping'].values() if len(c['ar'])-int(a)>16]))
  allstarts=read((Path('raw')/('r1-'+key+'-B03.json') if mode!='pilot' else Path('ops')/__import__('os').environ['REF_PILOT']/('p2:'+key+':3:audit.json')))['trace']['rounds']
  starts=sorted(set(next((x['before'] for x in allstarts if x['before']>=j),-1) for j in (0,32,64,128,256,512,1024,2048)))
  eligible=[i for i in starts if i>0 and len(c['ar'])-i>16]
  measured=bool(eligible and pos in (min(eligible),max(eligible)))
 snap=Snapshot(torch,worker,b,prefix,list(range(3,24,4)),0,audit,16,32)
 base=clone(b);base.spec_info=clone(b.spec_info)
 seed=base.spec_info
 z=dict(key=key,turn=turn,anchor=pos,prefix=prefix,sha=ids(list(r.origin_input_ids)+list(r.output_ids)),plans=plan,snapshot=snap.sha256,kv=snap.full_sha256,seed=digest(seed.hidden_states,seed.topk_index,seed.bonus_tokens),pages=digest(snap.prefix_pages),branches=[])
 def run(k,kind,rep=0,force=None):
  check=kind in ('check','force','again','common')
  c['sample_layers']=kind in ('common','force') and not c.get('artificial')
  c.update(force=force,inspect=check,clock=new_events() if kind=='profile' else None)
  torch.cuda.synchronize();a0=now();apply(worker,k);torch.cuda.synchronize();a1=now()
  snap.restore()
  trial=clone(base);trial.spec_info=clone(base.spec_info);trial.reqs=[copy(r)];trial.reqs[0].kv=copy(r.kv)
  torch.cuda.synchronize();a2=now()
  if c['clock']:c['clock']['whole'][0].record()
  result=launch(worker,trial,*args,**kw)
  if c['clock']:c['clock']['whole'][1].record()
  torch.cuda.synchronize();a3=now()
  n=int(result.accept_lens[0]);emitted=result.next_token_ids.flatten()[:n].tolist()
  assert 1<=n<=k+1 and int(result.new_seq_lens[0])==prefix+n
  row=dict(kind=kind,k=k,repeat=rep,wall_ns=a3-a2,switch_ns=a1-a0,restore_ns=a2-a1,logical=n,raw=emitted)
  if not audit:
   shown,reason=output_limit(emitted,(64 if mode=='pilot' else 4096)-pos,{156895})
   row.update(N=len(shown),end=reason,aligned=(shown==future[:len(shown)]),near=near,clip=len(shown)<n)
  if c['clock']:row['gpu']=collect(c['clock'])
  if check:
   row.update(audit_scores(c,emitted,n,k+1))
   assert c['positions'].flatten().tolist()==list(range(prefix,prefix+k+1))
   qo,ptr,idx,append=grouped.METRICS[k+1]
   assert int(qo[1]-qo[0])==k+1 and int(ptr[1]-ptr[0])==prefix
   assert torch.equal(idx[int(ptr[0]):int(ptr[1])],snap.prefix_pages)
   assert torch.equal(append.flatten(),snap.suffix_pages[:k+1])
   cc=snap.cache;si=snap.slot
   row['state']=digest(cc.temporal[:,si],*[item[:,si] for item in cc.conv])
   row['kv']=digest(*[v[snap.suffix_pages[:n]] for v in snap.kv_buffers])
   row['next_top1']=int(result.next_draft_input.topk_index.reshape(-1)[0])
   row['hidden_hash']=digest(result.next_draft_input.hidden_states)
   row['state_hash']=digest(cc.temporal[:,si])
   row['conv_hash']=digest(*[item[:,si] for item in cc.conv])
   row['valid_ring']=digest(*[getattr(cc,'replayssm_'+name)[:,si,:,:n] for name in ('beta','rawk','rawv','g')])
   row['target_kv']=digest(*[v[snap.suffix_pages[:n]] for v in snap.kv_buffers[:-2]])
   row['draft_kv']=digest(*[v[snap.suffix_pages[:n]] for v in snap.kv_buffers[-2:]])
   if audit:
    if kind=='common':c['base_hidden']=result.next_draft_input.hidden_states.clone()
    if kind=='force':row['seed_delta']=metrics(c['base_hidden'],result.next_draft_input.hidden_states)
   row['next_seed']=digest(result.next_draft_input.hidden_states,result.next_draft_input.topk_index)
   if audit:
    row['independent']=independent(snap,n)
    assert row['independent']['rel_l2']<1e-4,row
   row['chain']=c['proposed'].flatten()[1:].tolist()
  if kind=='features':
   chain=c['feature_chain'].flatten()[1:]
   logs=torch.cat([c['start_score'].reshape(1,-1),c['draft_logits']],0)
   assert len(chain)==len(logs)==15
   row['chain']=chain.tolist();row['features']=features(logs,chain)
   row['argmax_equal']=(logs.argmax(-1)==chain).tolist()
   assert all(row['argmax_equal']),row
  c.update(clock=None,force=None,inspect=False)
  return row
 try:
  c['artificial']=False
  first=run(3,'check');z['branches'].append(first)
  if audit:
   common=run(15,'common');z['branches'].append(common)
   full=c['proposed'].clone();reference=c['scores'].clone()
   if mode=='inspect':
    from layers import get,compare
    import os
    base_taps=c['fresh_taps']
    ardir=Path('ops')/os.environ['AR_REF']
    aname=f'p2:{key}:0:test'
    ar=read(ardir/(aname+'.json'))
    z['history_aligned']=ar['ids'][:pos]==list(r.output_ids)
    refs=[]
    if z['history_aligned']:
     for offset in range(16):
      point=ardir/(aname+'-%d.pt'%(pos+offset))
      if not point.exists() or (offset>0 and int(full.flatten()[offset])!=ar['ids'][pos+offset-1]):break
      refs.append(torch.load(point,map_location='cpu',weights_only=True))
    if refs:
     ar_taps={k:torch.cat([a[k] for a in refs],0) for k in refs[0]}
     z['ar_layers']=compare(ar_taps,base_taps,len(refs))
     z['ar_n']=len(refs)
     z['ar_scores']=metrics(ar_taps['target.logits'],base_taps['target.logits'][:len(refs)])
     z['ar_ids']=ar_taps['target.logits'].argmax(-1).tolist()
     z['ar_match']=z['ar_ids']==common['target'][:len(refs)]
    if turn==0:torch.save(base_taps,dest/(key+'.pt'))
   for k in range(1,16):
    row=run(k,'force',force=full.flatten()[:k+1]);z['branches'].append(row)
    row['delta']=metrics(reference[:k+1],c['scores'])
    if mode=='inspect':
     row['layers']=compare(base_taps,c['fresh_taps'],k+1)
    row['argmax_match']=row['target']==common['target'][:k+1]
    if row['logical']==common['logical']:row['same_post']={a:row[a]==common[a] for a in ['state','kv','next_seed','state_hash','conv_hash','next_top1','valid_ring','draft_kv','target_kv','hidden_hash']}
   if turn==0:
    c['artificial']=True
    valid=full.clone().flatten()
    for j in range(1,16):
     valid[j]=common['target'][j-1]
     common=run(15,'force',force=valid)
    z['all']=common
    for j in (1,7,15):
     neg=valid.clone();neg[j]=(neg[j]+1)%150000
     row=run(15,'force',force=neg);assert row['logical']==j
     neg[j+1:]=(neg[j+1:]+13)%150000
     second=run(15,'force',force=neg)
     row['rejection']=j;row['invariance']={a:row[a]==second[a] for a in ['state','kv','raw','next_seed']}
     z['branches'].append(row)
     assert all(row['invariance'].values()),row
  else:
   ix=c['anchor_no']+sum(key.encode())
   for rep in [1,2,3]:
    for k in order(ix,rep):z['branches'].append(run(k,'wall',rep))
   if measured:
    for rep in (1,2,3):
     for k in order(ix,rep):z['branches'].append(run(k,'profile',rep))
   for k in range(1,16):z['branches'].append(run(k,'check'))
   c['features']=True
   z['branches'].append(run(15,'features'));c['features']=False
   c['anchor_no']+=1
  again=run(3,'again');z['branches'].append(again)
  assert all(first[a]==again[a] for a in ('score_sha','raw','kv','state','next_seed'))
  if not audit:assert first['raw'][:len(c['ref'])-pos]==c['ref'][pos:pos+first['logical']]
  z['pass_restore']=True
 finally:
  apply(worker,3);snap.restore();snap.check()
  put(dest/f'{key}.{pos}.snapshot.json',z)
