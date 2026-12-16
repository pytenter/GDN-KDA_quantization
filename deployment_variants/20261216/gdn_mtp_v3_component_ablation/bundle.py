"""Create a local, unpushed CPU reproduction bundle without model weights or text."""
from base import *
import zipfile
def make():
 out=u/'V3_component_ablation_CPU.zip'
 cpath=src.relative_to(root)
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z0:
  for folder in [src,inp,w]:
   for file in sorted(folder.rglob('*')):
    if not file.is_file() or file.name.startswith('.') or '__pycache__' in file.parts:continue
    if folder==src and any(x.startswith('.') for x in file.relative_to(src).parts):continue
    z0.write(file,str(file.relative_to(root)))
  for p in [u/'gpu/config.json',w/'independent_inventory.json',w/'cpu_parity.json']:
   z0.write(p,str(cpath/'supplemental'/p.name))
  z0.write(src/'REPRODUCE.md','README.md')
 with zipfile.ZipFile(out) as z0:assert not z0.testzip()
 print(out,out.stat().st_size)
if __name__=='__main__':make()
