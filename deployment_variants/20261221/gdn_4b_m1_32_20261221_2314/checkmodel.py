from pathlib import Path
import os,json,hashlib
h=json.load(open("fingerprint4.json"));assert h['revision']=='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
for k,m in h['files'].items():
 p=Path(os.environ['M'])/k
 assert p.stat().st_size==m['bytes']
 with p.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['sha256'],k
 print(k,'ok',flush=True)
Path('ops/weight.ok').write_text(h['revision'])
