"""Read-only checks on the private KDA server. Write only numeric receipts and digests."""
from shared import *
from collections import Counter
import sys
def validate(d,base):
 private=Path('private')
 baseline=read(base/'results/protocol.json')
 release=read(base/'results/gate.json')
 device=rows(base/'results/sessions.csv')[0]['device']
 # Public hashes of 32 inputs and retained Qwen-derived training fits. No new prompts are loaded.
 for f in ['assets.json','inputs.csv','models.json']:assert sha(base/'results'/f)==sha(d/f)
 assert sha(private/'weights.sha')==sha(base/'private/weights.sha')
 assert (private/'weights.rc').read_text().strip()=='0'
 assert sum(': OK' in l for l in (private/'checks.log').read_text().splitlines())==42
 prod=read(base/'ops'/release['tag']/'manifest.json')
 locked=dict(layers=18,dtype='torch.float32',slots=32,tp=1,batch=1,target=16,extend=16)
 jobs=[];fl=[];n=0;hist=Counter()
 for root in sorted(Path('ops').iterdir()):
  if not (root/'manifest.json').is_file():continue
  spec=read(root/'manifest.json')
  assert all(spec[key]==prod[key] for key in ('gpu','uuid','torch','triton','sglang','python','cuda','argv','numeric','route','splits','block','loaded'))
  assert hashlib.sha256(spec['uuid'].encode()).hexdigest()==device
  def get(name):return read(root/name)
  if not (root/'exit.rc').exists():continue
  rc=int((root/'exit.rc').read_text())
  if rc:
   fl.append(dict(job=root.name,exit=rc,sha=sha(root/'engine.log')));continue
  assert get('pass.json')==dict(ok=True,n=32)
  state=get('state.json')
  assert state['cache_len']==32 and state['fold_on_commit']
  assert state['buffers']['temporal']['dtype']=='torch.float32'
  e=get('loaded.json');assert e['same_embed'] and e['same_head'] and e['dtype']=='torch.bfloat16'
  g=get('graphs.json');assert g['splits']==16 and len(g['states'])==15
  oldm=read(base/'ops'/release['tag']/'loaded.json')['sources']
  stable=[]
  for name,item in e['sources'].items():
   if name.startswith('sglang.') or name in ('grouped','numeric','numeric_mla','runner'):
    if name in oldm:
     assert item['sha256']==oldm[name]['sha256'],name
     stable.append(name)
  assert len(stable)>100
  traces=get('draft-route.json')
  route=traces['captures']
  assert all(v['split']==16 and v['causal'] and v['mla'] for v in route.values())
  assert len(list(root.glob('smoke-*.json')))==4
  for p in root.glob('smoke-*.json'):
   z=read(p);assert z['ok']
  jobs.append(dict(job=root.name,sources=sha(root/'source.sha'),rc=rc,graph_widths=len(g['states']),smoke=4,hits=traces['hits'],verified_sources=len(stable),frozen_argv_match=True))
 for rec in sorted(Path('raw').glob('*.sha')):
  m=read(rec);path=rec.with_suffix('.json');doc=read(path);assert sha(path)==m['sha']
  rid,key,label,tag=doc['rid'].split(':')
  assert rid=='p2' and label=='Q'
  ref=read(private/'reference'/('r1-'+key+'-A1.json'))
  assert doc['ids']==ref['ids'] and doc['finish']==ref['finish'] and doc['input_sha']==ref['input_sha']
  assert doc['n']==len(doc['ids']) and doc['cap']==4096
  for pos,digest in m['receipts'].items():
   assert sha(Path('ops')/m['dir']/f'{tag}-{key}-{pos}.json')==digest
  n+=1;hist[tag]+=1
 assert hist['scan']==hist['branch']==32 and all(v==32 for v in hist.values())
 assert len(jobs)>=2
 out=dict(jobs=jobs,failures=fl,phases=hist,validated_requests=n,device_sha256=device,original_argv_equal=True,weights_sha256=sha(private/'weights.sha'),parent=release['signature'],config=locked,compared_raw_against_A1=True)
 put(d/'verification.json',out)
 print('private verified',hist,len(jobs),len(fl))
if __name__=='__main__':validate(Path('results'),Path(sys.argv[1]))
