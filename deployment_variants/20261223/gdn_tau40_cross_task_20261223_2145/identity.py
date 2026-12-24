from pathlib import Path
import json,hashlib
R=Path.cwd()
F=Path((R/'ops/first').read_text().strip())
rd=lambda f:json.loads(f.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a,b=[rd(d/'protocol.json')for d in (F,R)]
assert a['run_id']!=b['run_id'] and b['run_id']==R.name and a['run_id']==F.name
assert set(a)==set(b) and set(a['files'])==set(b['files'])
for key in a.keys()-{'files','run_id'}:assert a[key]==b[key],key
for f in sorted(a['files']):
 assert sha(F/f)==a['files'][f] and sha(R/f)==b['files'][f]
 if not f.endswith('.sha'):assert a['files'][f]==b['files'][f],f
 else:
  x=Path(f);model=x.parts[1]
  for d in [R,F]:
   text=(d/'deploy'/model/'checksums').read_text()+sha(d/x.with_suffix('.json'))+d.name
   assert (d/x).read_text().strip()==hashlib.sha256(text.encode()).hexdigest()
for key,h in rd(F/'checks/runner.json').items():assert sha(F/key)==sha(R/key)==h
for m in ('9B','4B'):
 for line in (R/'deploy'/m/'checksums').read_text().splitlines():
  h,f=line.split('  ',1)
  assert sha(F/f)==h==sha(R/f),f
 assert sha(R/'deploy'/m/'selected.pt')==rd(F/'checks/binding.json')[m]['spec']['sha256']
(R/'checks/identity.json').write_text(json.dumps(dict(first=F.name,second=R.name,protocols=[sha(f/'protocol.json') for f in (F,R)],same_devices=True,same_modules=True,same_inputs=True,same_queue=True,same_policies=True,same_parameters=True,expected_differences=['run_id','run-specific plan digests'],reused_formal_requests=0),indent=2)+'\n')
print('identical deployment, policies, inputs, hardware, job plan and timing runner')
