"""Single resident CPU controller. Never take a busy GPU, never clear a live claim."""
from audit import *
import subprocess,time,fcntl,shutil,concurrent.futures,traceback,threading
from datetime import datetime,timezone
w=Path(__file__).resolve().parent
os.chdir(w)
os.umask(0o077)
tasks=read(w/'tasks.json');h=sha(w/'frozen.sha256')
guard=threading.Lock()
def note(event,**fields):
 with guard,(w/'journal.jsonl').open('a')as f:
  f.write(json.dumps(dict(time=time.time(),utc=datetime.now(timezone.utc).isoformat(),event=event,**fields))+'\n')
  f.flush();os.fsync(f.fileno())
def inventory(d):
 return subprocess.check_output(['nvidia-smi','-i',str(d),'--query-gpu=uuid,memory.used,memory.total,name','--format=csv,noheader,nounits'],text=True).strip().split(', ')
def step(name):
 j=tasks[name];d=j['device'];phase=j['phase'];out=w/'out'/name
 rc=w/(name+'.rc.json')
 if rc.exists() and read(rc)['code']==0:
  info=audit(w,name);atomic(out/'checked.json',info)
  note('revalidated',**info);return
 if rc.exists():assert read(rc)['protocol']==h
 while True:
  inv=inventory(d);space=shutil.disk_usage(w).free
  if int(inv[1])<256 and space>2*1024**3:break
  note('occupied',name=name,device=d,mib=inv[1],free_disk=space);time.sleep(120)
 attempt=1+len(list(w.glob(name+'.*.launch.json')))
 stem=w/(name+'.'+str(attempt))
 cmd=['bash','run.sh',name,str(d),phase,str(j['rep']),h]
 ticket=dict(name=name,attempt=attempt,protocol=h,command=cmd,card=inv,start=time.time())
 atomic(Path(str(stem)+'.launch.json'),ticket)
 with Path(str(stem)+'.log').open('xb')as f:
  child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
  ticket['pid']=child.pid
  note('running',name=name,pid=child.pid,device=d,attempt=attempt)
  code=child.wait()
 info=dict(ticket,end=time.time(),code=code)
 atomic(Path(str(stem)+'.exit.json'),info);atomic(rc,info)
 assert not code,(name,code)
 assert read(out/'manifest.json')['gpu_uuid']==inv[0]
 a=audit(w,name)
 if phase=='qualify':
  reg=read(w/'regression.json')
  for meth in ['lean','svip-tuned']:
   for k in j['keys']:
    old=reg[k+':'+meth]
    x=read(out/'requests'/f"early:{j['band']}:{k}:{meth}:0.json")
    assert old['short']==x['output_sha256'] and old['len']==len(x['ids']),(k,meth)
  a['r0_match']=True
 assert sha(w/'frozen.sha256')==h
 atomic(out/'checked.json',a);note('pass',elapsed=info['end']-info['start'],**a)
def lane(names):
 for name in names:
  try:step(name)
  except BaseException:
   note('failed',name=name,error=traceback.format_exc())
   raise
def both(g,pairs):
 chunks=[[f'{g}-{phase}-{d}-{rep}' for phase,rep in pairs] for d in range(2)]
 assert all(k in tasks for chunk in chunks for k in chunk)
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  jobs=[pool.submit(lane,c) for c in chunks]
  for jo in jobs:jo.result()
def main():
 subprocess.run(['sha256sum','--quiet','-c','frozen.sha256'],check=True)
 assert sha(w/'selected.pt')==read(w/'config.json')['paper']['sha256']
 note('start',protocol=h)
 for g in ['speed32','speed8']:
  both(g,[('qualify',0),('smoke',0)])
  note('qualified',band=g)
  both(g,[('highref',0),('hi',0),('ar',0)])
  both(g,[('ar',1),('hi',1),('cost',0)])
  note('completed_band',band=g)
 receipts=[read(w/'out'/n/'checked.json')for n in tasks]
 total=sum(a['requests']for a in receipts if a['phase']in('hi','ar'))
 assert total==2560
 atomic(w/'all_complete.json',dict(protocol=h,natural=total,verified=receipts))
 note('finished',total=total)
if __name__=='__main__':
 with open('queue.lock','w')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:main()
  except BaseException:
   note('exit_error',error=traceback.format_exc())
   raise
