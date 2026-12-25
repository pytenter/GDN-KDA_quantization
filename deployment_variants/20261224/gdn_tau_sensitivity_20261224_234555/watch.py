from pathlib import Path
import os,json,subprocess,time,datetime,shutil,fcntl
r=Path(os.environ['RUN']); here=Path(__file__).resolve().parent
lock=open(here/'watch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):
 try:return json.loads(p.read_bytes())
 except (ValueError,IOError):return {}
while True:
 st=read(r/'status.json')
 d=r/(r.name+'_'+st.get('phase',''))
 snap={'ts':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':st.get('phase'),'state':st.get('state'),'disk_mib':shutil.disk_usage(r).free//2**20}
 try:
  snap['gpus']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=8).strip().splitlines()
 except Exception as ex:snap['gpu_error']=type(ex).__name__
 snap['counts']={str(p.relative_to(d/'deploy')):sum(1 for f in (p/'requests').glob('*.json')) for p in d.glob('deploy/*/out/run*')}
 snap['qualification']=[str(p.parent.relative_to(d/'deploy')) for p in sorted(d.glob('deploy/*/out/qual*/complete.json'))]
 snap['divergence']=len(list(d.glob('deploy/*/out/*/*.divergence.json')))
 print(json.dumps(snap,separators=(',',':')),flush=True)
 if st.get('state') in ['COMPLETE','INCOMPLETE']:break
 try:
  with open(r/'master.lock','a') as m:
   fcntl.flock(m,fcntl.LOCK_EX|fcntl.LOCK_NB)
   break
 except BlockingIOError:pass
 time.sleep(60)
