from jobs4 import *
a=rd('config.json'); b=rd('two.json');pr=rd('prices.json')
def hx(y):return hashlib.sha256(json.dumps(y,sort_keys=True,separators=(',',':')).encode()).hexdigest()
res=dict(base=sha('config.json'),two=sha('two.json'),bands={})
for g in a['methods']:
 assert b['methods'][g].pop()=='linearM211'
 c=b['live'][g].pop('linearM211')
 d=a['live'][g]['linear11']
 assert d['feature']=='F1b' and not d['steps'] and d['schedule']==list(range(1,15))
 for label,e in [('M1',d),('M2',c)]:
  assert all(max(abs(u-v)for u,v in zip(e['total'][str(m)],pr[g][label]['charge'][m-1:],strict=True))<1e-12 for m in range(1,15))
 res['bands'][g]=dict(M1=hx(d['heads']),M2=hx(c['heads']),M1_charge=hx(d['total']),M2_charge=hx(c['total']),bindings=len(d['heads']),schedule=d['schedule'])
 assert {k:v for k,v in d.items()if k!='total'}=={k:v for k,v in c.items()if k!='total'}
assert a==b
res['only_charge_changed']=True
dump('release4/binding.json',res)
