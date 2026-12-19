"""A/B/C/D interventions are crossed with both forced widths before the live E arm."""
from decision import bind,hist,qualify
import random
audit='k n N raw_hash state conv target_kv draft_kv next_seed chain score_sha'.split()
def experiment(on,z,execute,same,past,tag,c):
 bind(on,z['key'])
 on.previous=past[-8:]
 assert len(on.previous)==min(z['turn'],8)
 z['history']=hist(on.previous)
 z['strict']=z['remaining']>4
 if tag=='cup':
  import kin
  kin.run(z,execute,same);return
 smoke=tag=='smoke'
 def one(name,arm,depth,kind,rep=-1):
  x=execute('Q',depth if arm=='A' else None,kind,rep,None if arm=='A' else name,arm,depth)
  x['policy']=name
  if depth:assert x['k']==depth
  if arm in 'DE':
   assert len(x['actions'])==1
   if arm=='E':assert x['k']==2+x['actions'][0][1]
  else:assert not x['actions']
  return x
 refs={};expected={}
 cells=[(name,arm,k) for name in ('EF1','EF2') for arm in 'ABCDE' for k in ([None] if arm=='E' else [2,3])]
 for name in ('EF1','EF2'):
  x=one(name,'E',None,'check')
  qualify(on,z['key'],name,x,z['history'])
  expected[name]=x
 for k in (2,3):
  refs[k]=one('EF1','A',k,'check')
 for cell in cells:
  name,arm,k=cell
  x=one(*cell,'check' if smoke or arm in 'DE' else 'warm')
  same(x,refs[x['k']],audit if x['kind']=='check' else audit[:4])
  if x['value']!=None:assert x['value']==expected[name]['value']
  if arm in 'DE':assert x['actions'][0][1]==expected[name]['k']-2
 if smoke:
  one('EF2','D',2,'line')
  return
 if not z['strict']:return
 random.Random(z['prefix_sha']).shuffle(cells)
 for rep in range(3):
  order=cells[rep*6:]+cells[:rep*6]
  if (rep+z['turn'])%2:order.reverse()
  for j,cell in enumerate(order):
   name,arm,k=cell
   x=one(*cell,'wall',rep);x['slot']=j
   same(x,refs[x['k']])
   if x['value']!=None:assert x['value']==expected[name]['value']
   if arm in 'DE':assert x['actions'][0][1]==expected[name]['k']-2
 # Separate CUDA events, collected after the last timed measurement per anchor.
 for cell in cells:
  name,arm,k=cell
  x=one(*cell,'line')
  same(x,refs[x['k']])
  if x['value']!=None:assert x['value']==expected[name]['value']
