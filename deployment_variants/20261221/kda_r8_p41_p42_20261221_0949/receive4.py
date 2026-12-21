"""Unpack verified public data, refusing unexpected paths. No saved SSH credentials."""
import os,sys,subprocess as sp,tarfile,tempfile,hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
root.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
 d=Path(scratch)
 archive=Path(sys.argv[2])
 with tarfile.open(archive,'r:gz') as tar:
  for t in tar:
   assert t.isfile() and t.name==Path(t.name).name and not t.name.startswith('.') and t.size<200000000
   path=d/t.name
   assert not path.exists()
   path.write_bytes(tar.extractfile(t).read())
 hashes=dict((line.split('  ')[1],line.split('  ')[0]) for line in (d/'CHECKSUMS.sha256').read_text().splitlines())
 assert {p.name for p in d.iterdir()}==set(hashes)|{'CHECKSUMS.sha256'}
 for key,h in hashes.items():assert sha(d/key)==h
 v=json.loads((d/'verification.json').read_bytes());assert v['ok'] and v['requests']==864
 for name in ('recompute4.py','stats4.py'):
  sp.run([sys.executable,'-B',str(here/name),str(d)],check=True)
 for p in d.iterdir():
  target=root/p.name
  assert not target.exists() or sha(target)==sha(p)
  p.replace(target)
 print('local_verified',len(hashes),flush=True)
