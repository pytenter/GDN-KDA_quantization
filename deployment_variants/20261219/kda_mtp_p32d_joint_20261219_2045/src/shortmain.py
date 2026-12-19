"""Only 32 exposed prompts. Resume at validated and individually sealed request boundaries."""
from pathlib import Path
import json,hashlib,sys,os
from runner import dest,read,put,h,ids
def seal(mode):
 files=[Path(x) for x in ('results/assets.json','results/inputs.csv','results/models.json','results/anchors.json','results/protocol.json','private/weights.sha')]
 if mode!='trace32':files.append(Path('frozen/short.json'))
 files+=sorted(Path('src').glob('*.py'))+[Path('src/single.sh')]
 return h(json.dumps([(str(x),h(x.read_bytes())) for x in files]).encode())
def panel(case,run,meta,order,mode):
 from execution import verify,reference
 phase=mode;assert mode in ('probe','opt')
 signature=seal(mode);plan=read('results/anchors.json')
 put(dest/'job.json',dict(phase=phase,seal=signature))
 # Warm full/native target and all segmented widths. A failed gate creates no sealed trace.
 case('he-speed32-02','Q','prefillwarm',32)
 for key in ['he-speed32-02','v3-speed32-098','he-speed32-05','v3-speed32-110']:case(key,'Q','smoke',64)
 put(dest/'warm.json',dict(ok=True))
 for row in sorted(meta,key=lambda r:(int(r['order']),r['fold'],r['group'],r['entropy'])):
  if row['group']!='speed32':continue
  key=row['key'];path=Path('raw')/(phase+'-'+key+'.json');ok=path.with_suffix('.sha')
  if ok.exists():
   rec=read(ok);assert rec['signature']==signature and rec['sha']==h(path.read_bytes())
   verify(read(path),key,'Q');continue
  assert not path.exists()
  doc=case(key,'Q',phase,4096)
  q=doc['trace']['rounds'];assert len(q)==plan[key]['count']
  assert all(t['k']==3 and t['ext_split']==16 and t['rows']==4 for t in q)
  live=[t['before'] for t in q]
  pts=sorted(set(min(live,key=lambda p:abs(p-(i+.5)*doc['n']/8)) for i in range(8)))
  assert pts==plan[key]['positions']
  receipts={}
  for pos in pts:
   f=dest/f'{phase}-{key}-{pos}.json'
   assert read(f)['ok']
   receipts[str(pos)]=h(f.read_bytes())
  if phase=='scan':assert all(len(t['short'])==3 for t in q)
  else:
   original=read(Path('private/scan')/('scan-'+key+'.json'))
   assert [(t['before'],t['L'],t['N']) for t in q]==[(t['before'],t['L'],t['N']) for t in original['trace']['rounds']]
  put(path,doc)
  put(ok,dict(sha=h(path.read_bytes()),dir=dest.name,signature=signature,receipts=receipts))
  print('SEALED',phase,key,len(q),len(pts),flush=True)
 assert len(list(Path('raw').glob(phase+'-*.sha')))==16
 if mode=='probe':case('v3-speed32-110','Q','cup',48)
 put(dest/'pass.json',dict(ok=True,n=16))
