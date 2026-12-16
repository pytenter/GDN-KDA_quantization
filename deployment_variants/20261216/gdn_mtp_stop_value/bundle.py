"""Build and then verify a standalone replay archive. No network or model loading."""
from common import *
import zipfile,re
from pathlib import PurePosixPath
import platform,torch,scipy,matplotlib
name='GDN_MTP_Stop_Value_20261216'
dest=O/(name+'.zip')
files={}
for folder,alias in [(S,'code'),(D,'data'),(R,'run'),(O,'results')]:
 for a in sorted(folder.rglob('*')):
  if not a.is_file() or a.name.startswith('.') or '__pycache__' in str(a):continue
  rel=a.relative_to(folder);tag=alias+'/'+str(rel)
  if alias=='run' and (rel.parts[0] in ['data','clean'] or rel.name=='contact.png'):continue
  if a.suffix in ['.zip','.sha256'] and a.name!='freeze.sha256':continue
  if alias=='results' and rel.name=='manifest.json':continue
  if a.suffix in ['.py','.json','.sh','.md','.txt','.csv']:
   assert ('/Use'+'rs/') not in a.read_text(),a
  files[tag]=a
for a in re.findall(r'\]\(([^)]+)\)',(O/'REPORT.md').read_text()):
 assert (O/a).is_file(),a
assert (O/'REPORT.html').read_text().count('data:image/png;base64,')==10
tests=lines(O/'reproduction.csv');assert all(r['match']=='1' for r in tests)
assert all(r['result']=='PASS' for r in lines(O/'checks.csv'))
assert all(sha(O/(k+'.csv'))==h for x in read(O/'plot_inputs.json').values() for k,h in x.items())
assert all((root/k).is_file() and sha(root/k)==v for f in ('sources','additional_sources') for k,v in read(D/(f+'.json')).items())
digs={n:sha(p) for n,p in files.items()}
manifest=dict(study=pr['study'],date='2026-12-16',device='CPU',backend=platform.machine(),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,matplotlib=matplotlib.__version__),historical_code=pr['reference'],protocol=pr,protocol_sha=sha(S/'protocol.json'),primary_clock='two fit, one held out, rotate and pool',primary_strict=2852,auxiliary_strict=727,primary_clock_count=128340,auxiliary_clock_count=10905,independent_prompts_per_length=64,original_sources=195,reproduced_files=len(tests),bootstrap_repetitions=10000,permutation_repetitions=10000,bootstrap_seed=446,new_head_seed=446,git_pushed=False,online_inference=False,files=digs)
(O/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
files['results/manifest.json']=O/'manifest.json';files['manifest.json']=O/'manifest.json'
files['REPRODUCE.md']=S/'REPRODUCE.md'
digs={n:sha(p) for n,p in files.items()}
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for a,p in sorted(files.items()):z.write(p,name+'/'+a)
 z.writestr(name+'/SHA256SUMS',''.join(v+'  '+k+'\n' for k,v in sorted(digs.items())))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None and len(z.namelist())==len(files)+1
 for a,v in digs.items():
  assert hashlib.sha256(z.read(name+'/'+a)).hexdigest()==v
print(dest.name,dest.stat().st_size,len(files)+1,sha(dest))
(dest.with_suffix('.zip.sha256')).write_text(f'{sha(dest)}  {dest.name}\n')
