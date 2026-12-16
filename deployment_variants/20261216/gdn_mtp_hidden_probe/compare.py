import sys,gzip,hashlib,zipfile,csv
from pathlib import Path
def semantic(p):
 h=hashlib.sha256()
 if p.suffix=='.npz':
  with zipfile.ZipFile(p) as z:
   for name in sorted(z.namelist()):h.update(name.encode());h.update(z.read(name))
 elif p.suffix=='.gz':h.update(gzip.open(p,'rb').read())
 else:h.update(p.read_bytes())
 return h.hexdigest()
if __name__=='__main__':
 ur,orr,ur2,orr2=map(Path,sys.argv[1:])
 out=[]
 for root,dst,label in [(ur,ur2,'run'),(orr,orr2,'results')]:
  for f in sorted(root.rglob('*')):
   if f.suffix not in ['.npz','.csv','.gz','.json','.png','.pkl','.md','.html']:continue
   rel=f.relative_to(root)
   if rel.parts[0] in ('logs','input','clean','package') or f.name in ('reproduction.csv','artifacts.csv','manifest.json'):continue
   if not f.is_file():continue
   a=semantic(f);b=semantic(dst/rel) if (dst/rel).is_file() else 'missing'
   out.append((label+'/'+str(rel),a,b,int(a==b)))
 with open(orr/'reproduction.csv','w') as f:
  w=csv.writer(f);w.writerow(['path','sha256','repeat','match']);w.writerows(out)
 bad=[x[0] for x in out if not x[3]];print(len(out),len(bad),bad[:20])
 assert len(out)>100 and not bad
