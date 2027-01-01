"""After verify.py: extract only aggregate scalar counts and audited times per public test ID."""
import csv,hashlib,sys,json,re
from pathlib import Path
root,dst=map(Path,sys.argv[1:]);assert __debug__
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
a=read(root/'ANALYZED.json')
assert a['summary']==sha(root/'share/SHA256SUMS') and a['audit']==sha(root/'QUEUE_AUDITED.json')
fields='phase model dataset unit slot arm stop output_tokens decode_tokens decode_seconds seconds rounds calls proposed accepted'.split()
rows=[]; seen=set()
for ph,n in [('01_pilot',354),('02_holdout',708)]:
 audit=read(root/ph/'audited.json')
 for i,m in enumerate(('9B','4B')):
  f=root/ph/f'gpu{i}.done.csv'
  assert sha(f)==audit['receipts'][f.name]
  with f.open() as src: data=list(csv.DictReader(src))
  assert len(data)==n
  for z in data:
   assert z['audit_ok']==z['ids_equal']=='1' and z['model']==m and z['phase']==ph
   assert z['arm'] in ('ar','svip-tuned','single104') and z['dataset'] in ('RB','LF','AH')
   assert re.fullmatch(r'(?:RB|LF|AH)-[A-Za-z0-9-]{1,25}',z['unit'])
   assert z['stop'] in ('length','stop','eos') and all(re.fullmatch(r'[0-9.eE+-]*',z[k]) for k in fields[7:]+['slot'])
   key=(z['unit'],m,z['arm']);assert key not in seen;seen.add(key)
   rows.append({k:z[k] for k in fields})
assert len(rows)==2124
with (dst/'timing.csv').open('x',newline='') as out:
 w=csv.DictWriter(out,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
print(len(rows),'measured timing rows exported')

