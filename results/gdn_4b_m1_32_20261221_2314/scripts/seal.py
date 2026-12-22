"""Check the allow-listed tree before sealing the standalone report."""
from pathlib import Path
import csv,hashlib,json,gzip,re
r=Path(__file__).resolve().parents[1]
def rd(p):return json.loads((r/p).read_bytes())
assert rd('data/4B/complete.json')['matched']==192
assert rd('tables/4B/independent.json')['passed'] and rd('tables/9B/independent.json')['passed']
for n in ['REPORT.md','REPORT.html','ANOMALIES.md','REPRODUCE.md']:
 assert (r/n).stat().st_size>500
files=[]
banned=re.compile(rb'(/root/|/Users/[^/]+/|/data[0-9]+/|/home/[^/]+/|\b[\w-]+-ssh\.[\w.-]+|\bconnect\.[\w.-]+|GPU-[a-f0-9]{8}-|ssh-(rsa|ed25519) |gh[pousr]_[0-9a-zA-Z]{28,}|"input_ids"\s*:|"ids"\s*:|"candidates"\s*:)',re.I)
for f in sorted(r.rglob('*')):
 if f.is_dir() or '__pycache__' in f.parts:continue
 assert not f.is_symlink()
 if f==r/'CHECKSUMS.sha256':continue
 assert f.name=='.gitattributes' or f.suffix in ('.csv','.gz','.sh','.py','.json','.jsonl','.sha256','.txt','.md','.html','.patch'),f
 name=str(f.relative_to(r))
 if f.suffix!='.gz' and name!='scripts/seal.py':assert not banned.search(f.read_bytes()),name
 if f.suffix=='.gz':
  with gzip.open(f,'rt')as g:
   header=next(csv.reader(g))
   assert not set(header)&{'ids','input_ids','raw_text','text','uuid','candidates','hostname','gpu_uuid'}
 files.append((hashlib.sha256(f.read_bytes()).hexdigest(),name))
(r/'CHECKSUMS.sha256').write_text(''.join(f'{digest}  {f}\n'for digest,f in files))
print('Sealed',len(files),'files')
