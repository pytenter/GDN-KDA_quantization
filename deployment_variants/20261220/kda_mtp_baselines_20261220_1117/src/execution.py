from runner import read,rows,put,dest,mode,block,ring,spec,ids,h
from pathlib import Path
import os
def go(run,inputs,meta,order,args):
 if mode=='collect':
  import torch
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
  return
 from plan import valid,persist,signature,MAP,check,path_for
 from calibrate import schedule,GRID
 gpu=int(os.environ['SLOT'])
 if mode in ('precheck','calibration'):
  tasks=[j for j in schedule() if j['gpu']==gpu]
  sample=tasks[0]['key']
  if mode=='precheck':
   for name in ('dv_0','specpp_2','specpp_7','svip_4','dv_3','svip_8'):
    a={'dv':'D','specpp':'E','svip':'F'}[name.split('_')[0]]
    doc=run(sample,name,'abs',64);ref=read('private/extra/'+sample+'.json')
    assert doc['ids']==ref['ids'][:64]
    # Override the independent check's training grid only for method name lookup.
    check(doc,a,name,'calibration')
    assert all(x['cpu_action_checks'] for x in doc['trace']['rounds'][:3])
  else:
   stamp=signature('calibration')
   assert stamp==read('frozen/cal_ready.json')['signature']
   for name in GRID:run(sample,name,'warm',16)
   for j in tasks:
    if valid(j,stamp,mode):continue
    d=run(j['key'],j['label'],'cal',192)
    persist(d,j,stamp,mode,dest)
 elif mode=='gate':
  refs=Path('private')/('gate'+str(gpu))
  refs.mkdir(exist_ok=True)
  keys=list(dict.fromkeys([order[0],*order[1:]]))
  for i,key in enumerate(keys):
   if not spec:
    d=run(key,0,'gate',96)
    check(d,'A','0','formal')
    put(refs/(key+'.json'),d)
   else:
    ref=read(refs/(key+'.json'))
    if i<2:
     d=run(key,'Q','audit',80)
     assert d['ids']==ref['ids'][:80]
     assert all(read(dest/f'audit-{key}-{j}.json')['ok'] for j in (0,3,7))
    for a in ('BCDEFG' if i%2==0 else 'GFEDCB'):
     lab=MAP[a];d=run(key,lab,'live',96)
     check(d,a,lab,'formal')
     assert d['ids']==ref['ids'] and d['finish']==ref['finish'],d['rid']
     if a in 'DEFG':assert all(x['cpu_action_checks'] for x in d['trace']['rounds'][:3])
  if spec:
   key=keys[0]
   for a in 'CDEFG':
    doc=run(key,MAP[a],'tail',2);check(doc,a,MAP[a],'formal')
    assert doc['ids']==read(refs/(key+'.json'))['ids'][:2]
 elif mode=='formal':
  stamp=signature(mode)
  assert stamp==read('frozen/protocol.json')['signature']
  tasks=[j for j in rows('results/panel.csv') if int(j['gpu'])==gpu and int(args[0])<=int(j['seq'])<=int(args[1])]
  assert tasks and all((j['method']=='A')==(not spec) for j in tasks)
  if spec:
   for j,a in enumerate('BCDEFG'):run(order[1],MAP[a],'warm',32)
  else:
   for key in order[:2]:run(key,0,'warm',32)
  for j in tasks:
   if valid(j,stamp,mode):continue
   doc=run(j['key'],MAP[j['method']],'r'+j['rep'],4096)
   persist(doc,j,stamp,mode,dest)
   for a in ('A' if spec else 'BCDEFG'):
    ref=Path('raw/formal')/(j['key']+'-'+a+'-r'+j['rep']+'.json')
    if ref.with_suffix('.sha').exists():
     other=read(ref)
     if other['ids']!=doc['ids'] or other['finish']!=doc['finish']:
      pos=next((p for p,(x,y) in enumerate(zip(doc['ids'],other['ids'])) if x!=y),min(doc['n'],other['n']))
      put(dest/('DIFF-'+j['id']+'-'+a+'.json'),dict(id=j['id'],vs=a,first=pos+1))
 else:raise ValueError(mode)
 put(dest/"pass.json",dict(ok=True))
