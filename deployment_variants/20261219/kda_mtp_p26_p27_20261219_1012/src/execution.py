"""Run a single block. The supervisor enforces all preconditions before measurement."""
from runner import read,rows,put,dest,mode,block,ring,spec,ids,h
from pathlib import Path
import os,json,time
def go(run,inputs,meta,order,args):
 k=3 if spec else 0
 if mode in ('micro','locate','cross'):
  take=read('frozen/micro.json')
  run(order[1],3,'warm',32)
  for key in args:
   m=take[key]
   doc=run(key,3,'micro',min(4096,max(m['starts'])+8) if mode!='cross' else 64)
   for t in (m['turns'] if mode!='cross' else [0]):
    assert read(dest/f'{key}.{t}.micro.json')['done']
   put(dest/f'{key}.valid.json',dict(n=doc['n'],sha=doc['output_sha']))
 elif mode in ('audit','inspect'):
  for key in order:run(key,3,'audit',64)
 elif mode in ('qual','arref','confirm'):
  for key in order:
   if ring:
    for i,s in enumerate(('1-7-2-15-3','3-15-2-7-1',*range(1,16))):
     run(key,s,'test'+str(i),128)
   else:run(key,k,'test',128)
  if mode=='qual':run(order[0],15 if ring else k,'long',4096)
 elif mode=='matched':
  run(order[1],3,'warm',32)
  for rep in [1,2]:
   for key in order[::(1 if rep==1 else -1)]:run(key,3,'paired'+str(rep),128)
 elif mode=='pilot':
  run(order[1],3,'warm',32)
  for key in args:run(key,3,'rebuild',64)
 elif mode=='fork':
  run(order[0],3,'warm',32)
  for key in args:
   x=run(key,3,'rebuild',4096)
   a=read(Path('raw')/('r1-'+key+'-B03.json'))
   assert x['ids']==a['ids'] and x['finish']==a['finish']
   assert [(v['before'],v['L'],v['N'],v['ext_split']) for v in a['trace']['rounds']]==[(v['before'],v['L'],v['N'],v['ext_split']) for v in x['trace']['rounds']]
   mapping=read(dest/(key+'.mapping.json'))
   assert len(set(mapping.values())-{None})==len(list(dest.glob(key+'.*.snapshot.json')))
   from queuecheck import lockid
   members=list(dest.glob(key+'.*.snapshot.json'))+[dest/(key+'.mapping.json'),dest/(x['rid']+'.json')]
   assert all(read(f)['pass_restore'] for f in members[:-2])
   put(dest/(key+'.validated.json'),dict(key=key,signature=lockid(),receipt=x['rid'],hash=x['output_sha'],files={p.name:h(p.read_bytes()) for p in members}))
 elif mode=='formal':
  from queuecheck import valid,lockid
  stamp=lockid()
  assert read('frozen/gate.json')['signature']==stamp
  jobs=rows(os.getenv('P26_PLAN','frozen/online.csv'))[int(args[0]):int(args[1])]
  assert all(j['block']==block and j['route']==os.environ['P26_ROUTE'] for j in jobs)
  for i in (list(range(1,16)) if ring else [k]):run(order[1],i,'warm',32)
  for j in jobs:
   if valid(j,stamp):continue
   m=j['method'];key=j['key'];rep=int(j['repeat'])
   doc=run(key,int(m[1:]) if ring else k,'r'+str(rep),4096)
   doc.update(signature=stamp,job=j)
   d=Path(os.getenv('P26_DATA','raw'))/f"r{rep}-{key}-{j['arm']}.json"
   ref=read(Path('private/reference')/(key+'.json'))
   if doc['ids']!=ref['ids'] or doc['finish']!=ref['finish']:
    from queuecheck import firstdiff
    put(dest/'DIVERGED.json',dict(job=j,at=firstdiff(doc['ids'],ref['ids']),ref=ref['output_sha'],got=doc['output_sha']))
    raise RuntimeError('DIVERGED '+str(j))
   assert not d.exists()
   put(d,doc)
   put(d.with_suffix('.sha'),{'sha':h(d.read_bytes()),'dir':dest.name})
   assert valid(j,stamp)
 else:raise ValueError(mode)
