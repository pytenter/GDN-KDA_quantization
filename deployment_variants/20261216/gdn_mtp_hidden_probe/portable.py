from common import *
import shutil,zipfile,platform
bundle=U/'package';bundle.mkdir(exist_ok=True)
def files(root):
 for f in sorted(root.rglob('*')):
  if not f.is_file() or '__pycache__' in f.parts or f.name.startswith('.'):continue
  yield f
def zipit(path,folders):
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for name,root in folders:
   for f in files(root):
    dst=name+'/'+str(f.relative_to(root));z.write(f,dst)
  z.writestr('CHECKSUMS.txt',''.join(sha(f)+'  '+n+'/'+str(f.relative_to(r))+'\n' for n,r in folders for f in files(r)))
 print(path,path.stat().st_size,sha(path))
which=sys.argv[1] if len(sys.argv)>1 else None
if which=='input':
 zipit(bundle/'input.zip',[('input',I)])
if which=='code':
 zipit(bundle/'source.zip',[('source',S)])
if which=='fits':
 selected=[f for f in files(U) if f.relative_to(U).parts[0] in ('fit','cost_inputs') or (f.parent==U and f.suffix=='.npz')]
 with zipfile.ZipFile(bundle/'fits.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for f in selected:z.write(f,'run/'+str(f.relative_to(U)))
  z.writestr('CHECKSUMS.txt',''.join(sha(f)+'  run/'+str(f.relative_to(U))+'\n' for f in selected))
if which=='publish':
 zipit(bundle/'findings.zip',[('results',O)])
 with open(bundle/'SHA256SUMS','w') as h:
  for n0 in ['source.zip','input.zip','fits.zip','findings.zip']:h.write(sha(bundle/n0)+'  '+n0+'\n')

 target=bundle/'GDN_MTP_Hidden_Probe_20261216.zip'
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED) as z:
  for name in ['source.zip','input.zip','fits.zip','findings.zip','SHA256SUMS']:z.write(bundle/name,name)
  z.write(S/'REPRODUCE.md','REPRODUCE.md')
 (bundle/(target.name+'.sha256')).write_text(sha(target)+'  '+target.name+'\n')
 print(target,target.stat().st_size,sha(target))
