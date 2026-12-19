"""Build and verify only a standalone redacted publication tree."""
from pathlib import Path
from hashlib import sha256
import zipfile,sys,os,re
def seal(p,write=False):
 files=sorted(f for f in p.rglob('*') if f.is_file() and f.name!='SHA256SUMS')
 lines=[]
 for f in files:
  name=str(f.relative_to(p))
  assert not f.is_symlink() and not name.startswith(('/', 'private','raw/','ops/')) and '__pycache__' not in name and not f.name.startswith('.'),name
  data=f.read_bytes()
  if f.suffix!='.gz':
   assert not re.search(rb'/data0[1-9]/|/U[s]ers/|GPU-[a-f0-9]{8}-|\.gpuhome\.cc|-----BEGIN [A-Z ]*PRIVATE KEY-----',data),name
  lines.append(sha256(data).hexdigest()+'  '+name+'\n')
 sums=p/'SHA256SUMS'
 if write:sums.write_text(''.join(lines))
 assert sums.read_text()==''.join(lines)
 print('SHA256 verification',len(files))
if __name__=='__main__':
 cmd,path=sys.argv[1:3];p=Path(path)
 seal(p,cmd=='zip')
 if cmd=='zip':
  dest=Path(sys.argv[3])
  with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for f in sorted(p.rglob('*')):
    if f.is_file():z.write(f,str(f.relative_to(p)))
  with zipfile.ZipFile(dest) as z:
   assert z.testzip() is None
   z.extractall(sys.argv[4])
  seal(Path(sys.argv[4]))
