"""Run from the private job directory. Never launches or restarts GPU jobs."""
import csv,sys,time,json,os,hashlib,subprocess
from pathlib import Path
def read(p):return json.loads(p.read_bytes())
def snap():
 now=time.time()
 logs=sorted(Path('ops').glob('*/engine.log'),key=lambda p:p.stat().st_mtime)
 if not logs:return
 log=logs[-1];job=log.parent.name
 b=log.read_bytes()[-65536:].decode('utf-8','replace').splitlines()
 rid=next((r.split(' ')[1] for r in reversed(b) if r.startswith(('BEGIN p2:','END p2:'))),'')
 rc=(log.parent/'exit.rc')
 extra=list(Path('private/extra').glob('*.json'))
 pub=list(Path('raw').glob('*.sha'))
 gpu=os.getenv('P2_GPU_UUID')
 data=''
 if gpu:
  data=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
 result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now)),job=job,extra=len(extra),marked=len(pub),diag=len(list(Path('ops').glob('diag*/*.ok'))),current=rid,age_s=int(now-log.stat().st_mtime),gpu_util_mem_temp=data,exit=rc.read_text().strip() if rc.is_file() else '')
 print(json.dumps(result),flush=True)
 return result
if __name__=='__main__':
 if '--watch' not in sys.argv:snap()
 else:
  while True:
   r=snap()
   if Path('results/audit.json').exists() or (r and r['exit'] and r['age_s']>120):break
   time.sleep(60)
