from decision import bind
from joint_check import check,route
import random
fields='k n N raw_hash state conv target_kv draft_kv next_seed chain score_sha accepted_logits'.split()
def experiment(on,z,execute,same,past,tag,c):
 key=z['key']
 bind(on,key)
 z['strict']=z['remaining']>4
 def one(name,kind='check',rep=-1):
  preset,choice,arm=route(name)
  x=execute('Q',preset,kind,rep,choice,arm)
  x['policy']=name
  assert x['launched']==x['width']==x['ext']==x['k']+1
  x['cpu_error']=check(on.bank,on.meta,key,name,x['k'],x['actions'],x['obs'],x['values'],x['gate'])
  return x
 cfg=['P1','P2','P3','DF0','OF1','Joint']
 ref={m:one(m) for m in cfg}
 for m in cfg[3:]:
  x=ref[m];same(x,ref['P'+str(x['k'])],fields)
 j=ref['Joint'];a=ref['DF0'];b=ref['OF1']
 assert j['actions']==a['actions']+([] if a['k']==1 else b['actions'])
 assert j['values']==a['values']+([] if a['k']==1 else b['values'])
 assert j['obs']==(a if a['k']==1 else b)['obs']
 if not z['strict'] or tag=='smoke':return
 random.Random(z['prefix_sha']).shuffle(cfg)
 for rep in range(3):
  order=cfg[rep*2:]+cfg[:rep*2]
  if (rep+z['turn'])%2:order.reverse()
  for slot,name in enumerate(order):
   x=one(name,'wall',rep);x['slot']=slot
   same(x,ref[name],['k','n','N','raw_hash','actions','obs','values','gate'])
