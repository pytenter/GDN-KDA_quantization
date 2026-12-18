"""Read-only. Requires only the frozen, exposed development subset."""
import array,sys,hashlib,json,collections
from pathlib import Path
def read(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(array.array('I',x)).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def diff(a,b):
 for i,(x,y) in enumerate(zip(a,b),1):
  if x!=y:return 'token',i,x,y
 return ('equal' if len(a)==len(b) else 'length_only',None,None,None)
def check(base,r):
 h=base/'main1';d=base/r
 if not d.exists():d=base/'repetition_audit'/r
 folds=read(h/'folds.json');ids=read(h/'input-tokens.json');plan=read(h/'new-test.json')
 assert sha(h/'folds.json')=='87849e52f34ce80f5346c67fdf6a03e021886d832c7362411271188d28336d9a'
 assert plan['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
 assert set(ids)==set(folds)=={c['key'] for c in plan['prompts']} and len(ids)==len(plan['prompts'])==64
 assert collections.Counter(p['group'] for p in plan['prompts'])=={'speed8':32,'speed32':32}
 for p in plan['prompts']:
  k=p['key'];a=folds[k];assert p['task']=='open_books' and all(a[x]==p[x] for x in ('prompt_id','source_id','input_sha256','group'))
  assert a['length']==len(ids[k]['input_ids']) and digest(ids[k]['input_ids'])==a['input_sha256']==ids[k]['input_sha256']
 root=d/'out/probe'; m=read(root/'manifest.json')
 card=read(d/'tasks.json')['probe']['device'];results=[]
 for file in sorted((root/'requests').glob('*.json')):
  t=read(file);key=t['key'];g=folds[key]['group'];i=folds[key]['device']^card
  ar=h/f'out/{g}-ar-{card}-{i}';u=read(ar/'requests'/f'early:{g}:{key}:ar:{i}.json')
  z=read(ar/'manifest.json')
  for field in ('gpu_uuid','model','sglang','torch','triton','seed','ring','controller'):assert z[field]==m[field],field
  assert z['protocol']==u['protocol']==sha(h/'frozen.sha256')
  assert t['protocol']==m['protocol']==sha(d/'frozen.sha256')
  assert u['input_sha256']==t['input_sha256']==folds[key]['input_sha256']
  assert sha(root/'rounds'/file.name)==t['rounds_sha256']
  for row in (u,t):assert digest(row['ids'])==row['output_sha256'] and len(row['ids'])==row['output_tokens']
  status,at,left,right=diff(u['ids'],t['ids'])
  results.append(dict(run=r,key=key,method=t['method'],gpu=card,status=status,first=at,AR=left,other=right,len_ar=len(u['ids']),length=len(t['ids']),end=t['finish']))
 assert len(results)==read(root/'complete.json')['requests']
 return results
if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1]),sys.argv[2])))
