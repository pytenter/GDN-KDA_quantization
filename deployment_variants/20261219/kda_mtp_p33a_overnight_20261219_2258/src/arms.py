from decision import bind
from joint_check import check,route
import ledger
from runner import read,rows
from functools import lru_cache
fields='k n N raw_hash state conv target_kv draft_kv next_seed chain score_sha accepted_logits'.split()
@lru_cache(None)
def planned():
 from collections import defaultdict
 z=defaultdict(list)
 for r in rows('plans/replay.csv'):
  if r['block']==ledger.block():z[r['prefix_sha']].append(r)
 return z,read('results/prior_anchors.json')
def experiment(on,z,execute,same,past,tag,c):
 key=z['key'];bind(on,key)
 z['strict']=z['remaining']>4
 cfg=['P2','P3','OF1']+([] if ledger.align else [ledger.block()+'_'+x for x in 'C0 H1 H2 H3 H4 H5'.split()])
 def one(name,kind='check',rep=-1):
  preset,choice,arm=route(name)
  x=execute('Q',preset,kind,rep,choice,arm)
  x['policy']=name
  assert x['launched']==x['width']==x['ext']==x['k']+1
  x['cpu_error']=check(on.bank,on.meta,key,name,x['k'],x['actions'],x['obs'],x['values'],x['gate'])
  return x
 ref={m:one(m) for m in cfg}
 assert ref['P2']['feature_sha']==ref['P3']['feature_sha']
 for m in cfg[2:]:
  x=ref[m];same(x,ref['P'+str(x['k'])],fields)
 if tag=='smoke':return
 plan,prior=planned()
 p=z['prefix_sha'];v=prior[p]
 assert z['strict'] and v['key']==key and v['pos']==z['pos']
 for m in ('P2','P3'):same(ref[m],v['check'][m],list(v['check'][m]))
 assert ref['OF1']['obs']==v['p'] and ref['OF1']['values'][0]==v['of']
 assert len(plan[p])==27
 for r in plan[p]:
  name=r['method'];x=one(name,'wall',int(r['rep']))
  x.update(slot=int(r['slot']),task_id=r['task_id'])
  same(x,ref[name],['k','n','N','raw_hash','actions','obs','values','gate'])
