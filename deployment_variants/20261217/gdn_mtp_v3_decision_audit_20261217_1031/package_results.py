"""Prepare a portable, measurement-only local bundle. No online services."""
from common import *
import gzip,zipfile,tempfile,re,subprocess,platform,numpy
def run(*a,cwd=D):
 return subprocess.run([sys.executable,'-B',*map(str,a)],cwd=cwd,check=True,capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED='446')).stdout
assert (R/'run_manifest.json').exists()
for n in ['verify_public.py','report.py','summarize.py','REPRODUCE.md','PROTOCOL.md','implementation.patch','panel-v2.patch']:
 shutil.copyfile(D/n,R/n)
def files():return sorted(f for f in R.iterdir() if f.is_file())
def sensitive(p):
 import re
 danger=rb'/(?:Users|home|data01|root|tmp|opt/conda|mnt|srv)/|(?:g[p]uhome|seetacloud)\.|GPU-[0-9a-fA-F]{8}-|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_-]{17,}|-----BEGIN .*PRIVATE KEY-----|(?:password|passphrase)\s*[:=]|\b(?:\d{1,3}\.){3}\d{1,3}:\d+\b'
 b=gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes()
 # Reject machine addresses, token streams and raw prompt/output columns
 assert not re.search(danger,b,re.I),p.name
 if '.csv' in p.name:
  assert not set(b.splitlines()[0].decode().split(',')).intersection(('text','prompt','answer','ids','input_ids','tokens','token_ids','gpu_uuid','hostname','argv','password'))
for f in files():
 assert f.suffix in ('.md','.json','.csv','.gz','.patch','.py') or f.name=='SHA256SUMS',f
 sensitive(f)
record=json.loads(run('verify_public.py',R,'--no-manifest'))
record.update(privacy_scan='no raw text or tokens, private paths, host labels, GPU UUIDs, credentials',numpy=numpy.__version__,analysis_python=platform.python_version())
write(R/'verification.json',record)
def sums():
 (R/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n'for p in files()if p.name!='SHA256SUMS'))
sums()
out=W/(W.name+'_results.zip');temp=out.with_suffix('.zip.part')
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
 for p in files():z.write(p,arcname=p.name)
with tempfile.TemporaryDirectory()as clean:
 with zipfile.ZipFile(temp)as z:z.extractall(clean)
 verified=json.loads(run('verify_public.py','.',cwd=clean));assert verified['status']=='PASS'
 assert verified['regenerated']==record['regenerated']
temp.replace(out)
print(out.name,len(files()),out.stat().st_size,sha(out),record['details'],len(record['regenerated']))
