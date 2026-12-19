from decision import bind,hist,qualify
from branches import digest
import random
fields='k n N raw_hash state conv target_kv draft_kv next_seed chain score_sha'.split()
committed='k n N raw_hash state conv target_kv draft_kv next_seed accepted_logits'.split()
def experiment(on,z,execute,same,past,tag,c):
 bind(on,z['key'])
 on.previous=past[-8:];assert len(on.previous)==min(z['turn'],8)
 z['history']=hist(on.previous);z['strict']=z['remaining']>4
 smoke=tag=='smoke'
 def one(name,kind='check',rep=-1,force=None,override=None):
  fixed=name.startswith('P')
  code='2' if name=='Native2' else 'Q'
  arm='A' if fixed or code=='2' else ('E' if name=='DF0' else name[0])
  choice=None if arm=='A' else 'DF0' if name=='DF0' else 'E'+name[1:]
  x=execute(code,int(name[-1]) if fixed else None,kind,rep,choice,arm,force,override)
  x['policy']=name;x['replacement']=override is not None
  assert x['launched']==x['width']==x['ext']==x['k']+1
  if force:assert x['k']==force
  if arm!='A':
   assert len(x['actions'])==1
   m,go,k=x['actions'][0]
   if not force:assert k==m+go
   if arm in 'HMO':assert x['gate']==arm
  else:assert not x['actions']
  return x
 refs={k:one('P'+str(k)) for k in (1,2,3)}
 ref={}
 for name in ('DF0','EF1','EF2'):
  a=one(name);qualify(on,z['key'],name,a,z['history'])
  same(a,refs[a['k']],fields)
  ref[name]=a
 same(one('Native2'),refs[2],fields)
 configs=['Native2','P1','P2','P3','DF0','EF1','EF2']
 for variant in 'HMO':
  for i in ('1','2'):
   name=variant+'F'+i
   x=one(name)
   baseline=ref['EF'+i]
   same(x,baseline,fields+['value','actions'])
   configs.append(name)
   if smoke:
    for k in [2,3,2]:
     a=one(name,force=k)
     same(a,refs[k],fields)
     assert a['value']==baseline['value'] and a['actions'][0][1]==baseline['actions'][0][1]
 # Alter only the rejected suffix. The final draft distribution and the
 # operationally committed prefix must stay unchanged.
 if smoke and z['turn']==0:
  z['negative']=[]
  for k in [2,3]:
   one('P'+str(k))
   valid=c['proposed'].flatten().clone()
   for j in range(1,k+1):
    valid[j]=c['scores'][j-1].argmax()
    winner=one('P'+str(k),override=valid)
   assert winner['n']==k+1
   for j in range(1,k+2):
    bad=valid.clone()
    if j<=k:bad[j]=(bad[j]+1)%150000
    first=one('P'+str(k),override=bad)
    assert first['n']==j
    alt=bad.clone()
    if j<k:alt[j+1:]=(alt[j+1:]+13)%150000
    for v in 'HMO':
     second=one(v+'F2',force=k,override=alt)
     same(first,second,committed)
     assert second['value']==ref['EF2']['value']
    z['negative'].append(dict(k=k,n=j,replaced=j<k))
 if not z['strict'] or smoke:return
 random.Random(z['prefix_sha']).shuffle(configs)
 for rep in range(3):
  order=configs[rep*4:]+configs[:rep*4]
  if (rep+z['turn'])%2:order.reverse()
  for j,name in enumerate(order):
   x=one(name,'wall',rep);x['slot']=j
   same(x,refs[x['k']])
   if x['choice']:same(x,ref[x['choice']],['value','actions'])
