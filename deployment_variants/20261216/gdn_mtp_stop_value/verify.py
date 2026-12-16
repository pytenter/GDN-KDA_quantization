"""Semantic comparison handles timestamps in archive formats."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('old_run',type=Path);p.add_argument('old_results',type=Path);args=p.parse_args()
log=[]
def compare(src,dst):
 def hashfile(f):
  if f.name.endswith('.gz'):return hashlib.sha256(gzip.open(f,'rb').read()).hexdigest()
  if f.suffix=='.npz':
   import zipfile
   h=hashlib.sha256()
   with zipfile.ZipFile(f) as z:
    for k in sorted(z.namelist()):h.update(k.encode());h.update(z.read(k))
   return h.hexdigest()
  return sha(f)
 for f in sorted(src.rglob('*')):
  rel=f.relative_to(src)
  if not f.is_file() or rel.parts[0] in ['logs','clean','data'] or f.name in ['manifest.json','reproduction.csv','REPORT.html','REPORT.md','REPRODUCE.md','RUN_INDEX.md'] or f.suffix not in ['.npz','.pkl','.json','.png','.pdf','.csv','.gz']:continue
  a=hashfile(f);b=hashfile(dst/rel)
  log.append(dict(path=('run/' if dst==R else 'results/')+str(rel),sha256=a,repeat=b,match=int(a==b)))
compare(args.old_run,R);compare(args.old_results,O)
write(O/'reproduction.csv',log)
bad=[r['path'] for r in log if not r['match']]
print('Total',len(log),'matches',len(log)-len(bad),'mismatches',bad[:15],Counter(Path(r['path']).suffix for r in log))
assert len(log)>350 and not bad
