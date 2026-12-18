"""Additional raw verification and matched time comparison. Run in the private parent after independent.py."""
import json,hashlib,struct,sys
from pathlib import Path
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ids(v):return hashlib.sha256(struct.pack('<%dI'%len(v),*v)).hexdigest()
root=Path(__file__).resolve().parents[2]/'gdn_mtp_component_selection_20261217_2025/main1'
fold=load(root/'folds.json')
def audit(path):
 d=Path(path);rows=load(d/'rows.json');out=[]
 for s in rows:
  k=s['key'];g=s['band'];dev=s['device'];m=s['method']
  rep=dev^fold[k]['device'];label='ar' if m=='ar' else 'hi'
  a=root/'out'/f'{g}-{label}-{dev}-{rep}';b=d/'out'/s['task']
  refs=[]
  for base,r in [(a,rep),(b,s['rep'])]:
   ref=base/'requests'/f'early:{g}:{k}:{m}:{r}.json'
   x=load(ref);conf=load(base/'manifest.json')
   assert x['protocol']==conf['protocol']==sha(base.parents[1]/'frozen.sha256')
   assert conf['gpu_uuid']==s['gpu'] and x['input_sha256']==fold[k]['input_sha256']
   assert (x['key'],x['method'],x['repeat'])==(k,m,r)
   assert x['output_sha256']==ids(x['ids']) and x['output_tokens']==len(x['ids'])
   assert x['first_tokens']==1 and x['first_packet']-x['start']==x['ttft']
   assert x['decode_seconds']==x['end']-x['first_packet'] and x['decode_tokens']==len(x['ids'])-1
   if m!='ar':assert sha(base/'rounds'/ref.name)==x['rounds_sha256']
   refs.append((x,sha(ref),sha(base/'manifest.json')))
  (x,u,h),(y,v,t)=refs
  common=next((i for i,(p,q)in enumerate(zip(x['ids'],y['ids']))if p!=q),min(x['output_tokens'],y['output_tokens']))
  assert s['old_cmp']['first']==(common+1 if common<min(x['output_tokens'],y['output_tokens'])else None)
  # Do not interpolate packets. Include only equal end positions that also have equal IDs through the packet.
  windows=[]
  for z in ['256','1024','2048','4096']:
   if z not in x['milestones'] or z not in y['milestones']:continue
   n,tx=x['milestones'][z];l,ty=y['milestones'][z]
   if n==l and common>=n:
    windows.append(dict(threshold=int(z),packet=n,decode=n-1,old=tx-x['first_packet'],new=ty-y['first_packet'],hash=ids(x['ids'][:n])))
  out.append(dict(key=k,band=g,fold=fold[k]['fold'],device=dev,method=m,prior_rep=rep,rep=s['rep'],common=common,
      old_source=u,old_manifest=h,new_source=v,new_manifest=t,old_protocol=x['protocol'],new_protocol=y['protocol'],
      first_tokens=1,old_n=x['output_tokens'],n=y['output_tokens'],old_end=x['finish'],end=y['finish'],
      old_graph=x.get('graph_steps'),old_steps=x.get('draft_steps'),graph=y.get('graph_steps'),steps=y.get('draft_steps'),
      windows=windows))
 assert len({(r['key'],r['method'])for r in out})==len(out)
 print(path,len(out),'verified',sum(len(r['windows'])for r in out),'matched windows')
 (d/'paired_cost.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':
 for path in sys.argv[1:]:audit(path)
