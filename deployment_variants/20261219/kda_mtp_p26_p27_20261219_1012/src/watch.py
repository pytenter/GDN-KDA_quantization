"""Single read-only monitor. No automatic GPU reclamation."""
import time,subprocess,os,json,datetime,sys
from pathlib import Path
from runner import read
def sample():
 dirs=[p for p in Path('ops').iterdir() if p.is_dir() and (p/'engine.log').is_file()]
 p=max(dirs,key=lambda p:(p/'engine.log').stat().st_mtime)
 def count(path,m):return len(list(Path(path).glob(m)))
 dev=subprocess.run(['nvidia-smi','-i',os.environ['P2_GPU_UUID'],'--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm,power.draw','--format=csv,noheader,nounits'],text=True,capture_output=True)
 status=dict(now=time.time(),name=p.name,mtime=max(f.stat().st_mtime for f in p.iterdir()),exit=int((p/'exit.rc').read_text()) if (p/'exit.rc').exists() else None,device=dev.stdout.strip(),formal=count('raw','*.sha'),extra=count('extra','*.sha'),micro=count('ops','*/*.micro.json'),reconstructed=count('ops','*/*.validated.json'),snapshots=count('ops','*/*.snapshot.json'),final=Path('ops/all-complete.json').exists())
 print(json.dumps(status),flush=True)
 return status
while True:
 v=sample()
 if v['final'] or '--once' in sys.argv or (len(sys.argv)>1 and Path(sys.argv[1]).exists()):break
 time.sleep(30)
