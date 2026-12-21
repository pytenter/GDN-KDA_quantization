from pathlib import Path
import ledger as a
from runner import read,put,dest,ids,h
def panel(case,run,meta,order,mode):
 assert mode=='opt'
 case('he-speed32-02','Q','prefillwarm',32)
 if a.align or a.replay:
  report=[]
  for key in ['he-speed32-02','v3-speed32-096','v3-speed32-098']:
   doc=case(key,'Q','smoke',64);t=doc['trace']['rounds']
   report.append([key,len(t),doc['finish'],doc['output_sha']])
  put(dest/'warm.json',report)
  if a.align:
   checks=[read(f) for f in dest.glob('smoke-*.json')]
   assert len(checks)>=9 and all(t['ok'] for t in checks)
   put(dest/'pass.json',dict(ok=True,n=len(checks)));return
 else:
  assert a.collect
  case('v3-speed32-096','Q','prefillwarm',16)
  put(dest/'warm.json',dict(ok=True))
 for task in a.plan('capture'):
  key=task['key'];name=task['task_id']
  if a.collect and a.sealed('capture',name,True):continue
  if a.replay:
   need={r['pos'] for r in a.plan('replay') if r['key']==key and r['block']==a.block()}
   if all(a.sealed('replay',a.block()+'-'+key+'-'+p,True) for p in need):continue
  doc=case(key,'Q','opt',4096);rd=doc['trace']['rounds']
  source=read(Path('private/scan')/('scan-'+key+'.json'))['trace']['rounds']
  assert [(t['before'],t['L'],t['N']) for t in rd]==[(t['before'],t['L'],t['N']) for t in source]
  assert all(t['k']==3 and t['draft']==1 and t['extend']==1 and t['target_launch']==4 for t in rd)
  if a.collect:
   inp=read('private/inputs.json')[key]
   for j,t in enumerate(rd):
    t['prefix_sha']=ids(inp+doc['ids'][:t['before']])
    assert max(abs(t['hidden'][p]-source[j]['short'][i][0]) for i,p in enumerate(['p1','p2']))<2e-5
   a.seal('capture',name,doc,[dest/(key+'.pt')])
  else:assert all(a.sealed('replay',a.block()+'-'+key+'-'+p,True) for p in need)
 put(dest/'pass.json',dict(ok=True,n=16))
