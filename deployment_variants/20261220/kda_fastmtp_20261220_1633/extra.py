"""Full-history, one-round counterfactuals. Run only after fixed k natural timings.
The chooser sees only its causal inputs, never labels. Nothing is trained or tuned here.
"""
import torch,ast,os,hashlib
from pathlib import Path
from types import SimpleNamespace
from copy import copy
from time import perf_counter_ns
from runner import read,put,rows,dest,ids
from branches import clone
from telemetry import new_events,collect as event_report
from p1_kernel import current
from actions import act
from quality_taps import Q
source=Path('src/controller.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()=='ff2b42d06fa256cca5b1f3c4e215eee69eb045242ce04f94bb5573d9efbca44c'
assert hashlib.sha256(Path('results/models.json').read_bytes()).hexdigest()=='7c9c48ea190be2762e4eeffe19f734f93c86cdf0b38c380f10c9c251dd7b6980'
# Reuse only Online.decide byte-for-byte, without loading or starting any other baseline.
method=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='decide')
exec(compile(ast.Module(body=[method],type_ignores=[]),'frozen/Online.decide','exec'))
folds=read('results/models.json')
meta={x['key']:x for x in rows('results/inputs.csv')}
def decide_offline(key,chain,logits):
 r=meta[key];model=folds[r['fold']];band={'speed8':'8K','speed32':'32K'}[r['group']]
 assert key in model['test'] and key not in model['train']+model['external']
 table=model['cost'][band];p=logits.new_tensor(table['charge'])
 s=SimpleNamespace(values=logits.new_zeros((1,15,8)),tokens=torch.tensor([chain],device=logits.device),logits=logits,block=1024,parts=(logits.shape[1]+1023)//1024)
 s.reduction=logits.new_empty(15,s.parts,3)
 ctl=SimpleNamespace(price=p,seg=s,answer=s.tokens.new_zeros(()),head={})
 for m in range(1,15):
  ctl.head[m]=[logits.new_tensor(model['heads'][str(m)][name]) for name in ('mean','std','w','b')]
  current(s,m-1)
  decide(ctl,15,1,m)
  best,action=divmod(int(ctl.answer.item()),32);action-=1
  if action>0:
   assert m<=action<=15
   return dict(k=action,m=m,best=best,fold=r['fold'])
 raise AssertionError('no stop')
def collect(worker,b,args,kw,c,apply,launch,base,snap,r,chain,n,key,pos,smoke):
 name=f'{key}-{pos}'
 assert ids(chain)==read(Path('../ops')/(Q+'-v1')/(name+'-15.seal'))['sha']
 start=c['start_score'].reshape(-1).clone()
 def trial(k,kind):
  c['inspect']=kind=='feature';c['features']=kind=='feature'
  apply(worker,k)
  snap.restore()
  t=clone(base);t.spec_info=clone(base.spec_info);t.reqs=[copy(r)];t.reqs[0].kv=copy(r.kv)
  e=new_events() if kind=='events' else None;c['clock']=e
  torch.cuda.synchronize();t0=perf_counter_ns()
  if e:e['whole'][0].record()
  result=launch(worker,t,*args,**kw)
  if e:e['whole'][1].record()
  torch.cuda.synchronize();dt=perf_counter_ns()-t0
  c['clock']=None
  assert int(result.accept_lens[0])==min(k,n-1)+1
  assert int(result.new_seq_lens[0])==int(b.seq_lens[0])+min(k,n-1)+1
  return (dt,event_report(e) if e else None)
 try:
  trial(15,'feature')
  assert c['feature_chain'].flatten()[1:].tolist()==chain
  logits=torch.cat((start[None],c['draft_logits']),0).float().contiguous()
  assert len(logits)==15 and torch.isfinite(logits).all()
  assert torch.equal(logits.max(-1).values,logits[torch.arange(15),torch.tensor(chain,device='cuda')])
  selected=decide_offline(key,chain,logits)
  timing={k:[] for k in range(1,16)}
  order=list(range(1,16));pivot=pos%15;order=order[pivot:]+order[:pivot]
  for rep in range(3):
   for k in (order if rep==0 else order[::-1] if rep==1 else order[5:]+order[:5]):
    dt,_=trial(k,'wall');timing[k].append(dt)
  events={k:trial(k,'events')[1] for k in order}
  put(dest/(name+'.inc'),dict(key=key,arm=Q,anchor=pos,chain=ids(chain),selected=selected,timing=timing,events=events))
 finally:
  c['features']=False;c['inspect']=True;c['clock']=None
  apply(worker,3);snap.restore();snap.check()
