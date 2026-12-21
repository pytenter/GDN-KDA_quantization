"""The independent telemetry process never calls a CUDA runtime."""
from lib4 import *
import fcntl
lock=open('ops/parent.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def parents(pid):
 ans=[]
 while pid>1:
  p=Path('/proc')/str(pid)
  if not p.exists():break
  ans.append(pid)
  pid=int((p/'stat').read_text().split(') ')[1].split()[1])
 return ans
while not (D/'public/verification.json').exists():
 try:
  sample=[]
  for r in out(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader']).splitlines():
   x,dev=r.split(', ')
   pid=int(x);proc=Path('/proc')/x
   if not proc.exists():continue
   wd=(proc/'cwd').resolve()
   if not wd.is_relative_to(D):continue
   par=parents(pid)
   if len(par)<2:continue
   env=dict(s.split('=',1) for s in (Path('/proc')/str(par[1])/'environ').read_bytes().decode(errors='ignore').split('\0') if '=' in s)
   if 'P4_ROLE' not in env:continue
   assert env['CUDA_VISIBLE_DEVICES']==env['P2_GPU_UUID']==dev==read('manifest.json')['cards'][env['P4_ROLE']]
   sample.append(dict(pid=pid,parents=par,time=time.time(),uuid=dev,wd=str(wd),env={k:env.get(k) for k in ('GDN_EVIDENCE','SLOT','P4_ROLE','P4_STAGE','CUDA_VISIBLE_DEVICES','P2_DRAFT','TRITON_CACHE_DIR','P4_PORT')}))
  if sample:
   with open('logs/bindings.jsonl','a') as f:f.write(json.dumps(sample)+'\n')
 except (FileNotFoundError,ProcessLookupError,sp.CalledProcessError):pass
 time.sleep(15)
