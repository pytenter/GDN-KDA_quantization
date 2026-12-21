from runner import read,rows,put,dest,mode,block,ring,spec,ids,h
from pathlib import Path
from policy import limits,stop
def reference(key):
 return read('private/reference/r1-'+key+'-A1.json')
def verify(doc,key,a):
 ref=reference(key);cap=doc['cap'];ids0=ref['ids'][:cap]
 assert doc['input_sha']==ref['input_sha'] and ids(doc['ids'])==doc['output_sha']
 if doc['ids']!=ids0 or (len(ref['ids'])<=cap and doc['finish']!=ref['finish']):
  z=next((i for i,(u,v) in enumerate(zip(doc['ids'],ids0)) if u!=v),min(len(doc['ids']),len(ids0)))
  put(dest/'DIVERGED.json',dict(rid=doc['rid'],first=z+1,expect=ids0[z:z+3],got=doc['ids'][z:z+3],expected_finish=ref['finish'],got_finish=doc['finish']))
  raise ValueError(doc['rid']+' differs from A1')
 if len(ref['ids'])>cap:assert doc['finish']['type']=='length'
 assert doc['first_n']==1 and doc['n']==len(ids0)
 if a=='A':return
 pos=1
 for r in doc['trace']['rounds']:
  k=r['k'];assert r['ext_split']==16 and r['rows']==r['w']==r['ext_w']==k+1 and r['fold']==1
  assert r['before']==pos and 0<r['N']<=r['logical']==r['L']+1<=k+1
  pos+=r['N']
  if pos<doc['n']:assert r['N']==r['logical']
  if a=='B':assert k==2
  if a in 'CDEF':
   top,flag=limits(a)
   for i,(m,best,act) in enumerate(r['actions']):
    assert m==i+1 and act==stop(m,best,top,flag) and act==(k if m==len(r['actions']) else -1)
   assert 0<len(r['actions'])<=k<=top
 assert pos==doc['n']
def go(run,inputs,meta,order,args):
 def case(key,a,tag,cap):
  doc=run(key,{'A':0,'B':2}.get(a,a),tag,cap)
  verify(doc,key,a)
  return doc
 if mode=='collect':
  import os,hashlib,torch
  from train_receipts import collect_data
  for ix,item in enumerate(meta):
   if ix%2!=int(os.environ['SLOT']):continue
   key=item['key'];path=Path('private/extra')/(key+'.json')
   if path.exists():
    doc=read(path);assert doc['input_sha']==item['ling_sha256'] and ids(doc['ids'])==doc['output_sha']
    if (Path('raw/train')/(key+'.json')).exists():
     assert read(Path('raw/train')/(key+'.json'))['json']==h(path.read_bytes())
     assert h(path.with_suffix('.pt').read_bytes())==read(Path('raw/train')/(key+'.json'))['head']
     continue
   doc=run(key,'Q','train',192)
   assert all(x['k']==15 and x['fold']==1 and x['w']==16 and x['ext_split']==16 for x in doc['trace']['rounds'])
   collect_data(key,path,doc,item)
  put(dest/"pass.json",dict(ok=True))
 elif mode=='gate':
  case(order[1],'B','warm',32)
  for j,key in enumerate(dict.fromkeys([order[1],order[0]])):
   case(key,'Q','audit',80)
   for a in 'BCDEF':case(key,a,'test',64)
  for key in order[2:]:
   if key==order[0]:continue
   for a in 'CDFE':case(key,a,'test',48)
  put(dest/'pass.json',dict(ok=True))
 elif mode=='diag':
  case(order[1],'D','warm',48)
  for r in meta:
   key=r['key'];p=dest/(key+'.ok')
   if any(Path('ops').glob('diag*/'+p.name)):continue
   case(key,'D','time',64);put(p,dict(ok=True))
 elif mode=='formal':
  from plan import valid,signature,location
  stamp=signature()
  assert stamp==read('frozen/gate.json')['signature']
  jobs=rows('frozen/panel.csv')[int(args[0]):int(args[1])]
  assert all(j['block']==block for j in jobs)
  if ring:
   for i in range(1,16):run(order[1],i,'warm',32)
   for a in 'CDEF':case(order[0],a,'warm',64)
  else:
   for k in order[:2]:case(k,'A','warm',64)
  for j in jobs:
   if valid(j,stamp):continue
   doc=case(j['key'],j['method'],'r'+j['rep'],4096)
   doc.update(signature=stamp,job=j)
   path=location(j);assert not path.exists()
   put(path,doc);put(path.with_suffix('.sha'),dict(sha=h(path.read_bytes()),dir=dest.name))
   assert valid(j,stamp)
 else:raise ValueError(mode)
