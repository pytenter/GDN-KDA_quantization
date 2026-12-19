"""Build a public-safe archive from the isolated directory and the hashed parent subset."""
from shared import *
import sys,re,zipfile
def sign(d):
 files=[p for p in sorted(d.rglob('*')) if p.is_file() and p.name not in ('SHA256SUMS','.DS_Store') and '__pycache__' not in p.parts]
 for p in files:
  assert not p.is_symlink() and p.suffix not in ['.pt','.bin','.key','.log','.npz','.pkl']
 json=(d/'SHA256SUMS')
 json.write_text(''.join(sha(p)+'  '+p.relative_to(d).as_posix()+'\n' for p in files))
 return files+[json]
def pack(target):
 s=Path(__file__).resolve().parent
 root=s.parents[2];d=root/'results'/s.name;a=root/'results/kda_mtp_p32a_short_chain_20261219_1743'
 files=sign(s)+sign(d)
 for row in (s/'parents.sha').read_text().splitlines():
  value,f=row.split()
  assert sha(a/f)==value
  files.append(a/f)
 assert len(files)==len(set(files))
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
  for p in sorted(files):
   body=gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes()
   assert not re.search(rb'/[U]sers/|/[d]ata01/|/[r]oot/|/[h]ome/|[@][A-Za-z0-9.-]+gpu[h]ome|-----[B]EGIN .*? KEY-----|"(?:ids|input_ids|output_ids|prompt|answer|password|secret|hidden_states)"\s*:',body),str(p)
   f.write(p,p.relative_to(root).as_posix())
 with zipfile.ZipFile(target) as f:assert f.testzip() is None
 print(len(files),target.stat().st_size,sha(target))
if __name__=='__main__':pack(Path(sys.argv[1]))
