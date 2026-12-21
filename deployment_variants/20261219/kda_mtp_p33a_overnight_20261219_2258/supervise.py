"""Unattended runner. Only this run's own live process group is eligible for recovery."""
import fcntl,sys,os,subprocess,time,json,signal,traceback,shutil,collections,csv
from pathlib import Path
from runner import read,put,rows
import ledger as a
OPS=Path('ops')
GPU=os.getenv('P2_GPU_UUID')
START=time.time()
STAGES=['qual','capture','fit','smoke','replay_LC','wave_1','wave_2','replay_LD','wave_3','replay_MC','wave_4','replay_MD','wave_5','wave_6','wave_7','wave_8','aa_1','aa_2']
def lock():
 f=open(OPS/'supervise.lock','a')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return f
def tick(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split(') ')[-1].split()[19]
 except (OSError,IndexError):return None
def query(args):
 return subprocess.check_output(['nvidia-smi','-i',GPU,args,'--format=csv,noheader,nounits'],text=True,timeout=25).strip()
def gpu():
 try:
  data=query('--query-gpu=uuid,memory.free,utilization.gpu,temperature.gpu,power.draw').split(', ')
  assert data[0]==read('results/protocol.json')['device']==GPU
  pids=query('--query-compute-apps=pid').splitlines()
  return dict(free=int(data[1]),util=int(data[2]),temps=data[3:],processes={p:tick(p) for p in pids})
 except Exception as e:return dict(issue=str(e))
def available(g):
 if 'issue' in g or g['free']<23500 or g['processes']:return False
 try:
  with open('../.kda-p2-'+GPU+'.lock','a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return False
 return True
def incident(stage,tag,why):
 print('ERROR',stage,tag,why,flush=True)
 with open(OPS/'failures.jsonl','a') as f:f.write(json.dumps(dict(time=time.time(),stage=stage,attempt=tag,error=why))+'\n')
def mark(stage,tag):put(OPS/'ok'/stage,dict(attempt=tag,ts=time.time()))
def note(stage,mode='running',path=None,child=None,info=None):
 stamps=[p for p in Path('raw').glob('*/*/seal.json')]
 counts=collections.Counter(p.parent.parent.name for p in stamps);counts['replay']*=27
 recent=max(stamps,key=lambda p:p.stat().st_mtime,default=None)
 latest=recent.parent.name if recent else None
 last=''
 if path and path.exists():
  with open(path,'rb') as f:
   f.seek(max(0,path.stat().st_size-8192))
   t=f.read().decode(errors='replace').splitlines()
   last=t[-1][:180] if t else ''
 active=path.parent/'active.json' if path else None
 if active and active.is_file() and active.parent!=OPS:last=read(active)['task_id']
 n=counts['natural']+counts['aa']
 est=None
 if n>=8:
  ts=sorted(read(f)['ts'] for f in stamps if f.parent.parent.name in ('natural','aa'))
  elapsed=(ts[-1]-ts[0])/(len(ts)-1)
  est=round((1280-n)*elapsed+max(0,4-counts['replay']/3348)*450)
 failure=OPS/'failures.jsonl'
 data=dict(stage=stage,status=mode,controller=os.getpid(),start_tick=tick(os.getpid()),heartbeat=time.time(),current=last,counts=counts,failed_attempts=len(failure.read_text().splitlines()) if failure.exists() else 0,latest=latest,log=str(path or 'ops/supervisor.log'),child=child,device=info,estimated_remaining_s=est,estimator='rolling realised wall time incl restarts; 450 s per remaining replay block, uncertain before first complete wave')
 put('status.json',data)
 with open(OPS/'heartbeat.jsonl','a') as f:f.write(json.dumps(data)+'\n')
def wait_gpu(stage):
 while True:
  u=gpu()
  if available(u):return
  note(stage,'waiting_for_original_gpu',info=u);time.sleep(40)
def childrun(stage,tag,cpu=False):
 env=dict(os.environ,P33_JOB=stage,BAND='32K')
 if cpu:cmd=[sys.executable,'-uB','train33.py']
 else:cmd=['bash','run.sh',tag,'closed' if stage.startswith(('wave','aa','smoke')) else 'opt']
 log=OPS/(tag+'.log');path=log if cpu else OPS/tag/'engine.log'
 with open(log,'x') as fp:
  p=subprocess.Popen(cmd,env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
  stamp=tick(p.pid);id0=dict(pid=p.pid,proc_start=stamp,cmd=cmd,attempt=tag,started=time.time())
  put(OPS/(tag+'.start'),id0)
  prior=None;last=time.time()
  while p.poll() is None:
   u={} if cpu else gpu()
   size=path.stat().st_size if path.exists() else 0
   if size!=prior or u.get('util',0)>0:last=time.time();prior=size
   note(stage,path=path,child=id0,info=u)
   if time.time()-last>1200:
    owned=tick(p.pid)==stamp and os.getpgid(p.pid)==p.pid and stamp
    put(OPS/(tag+'.stall'),dict(process=id0,device=u,owned=bool(owned)))
    if owned and (cpu or u.get('util')==0):
     os.killpg(p.pid,signal.SIGTERM)
     try:p.wait(timeout=60)
     except subprocess.TimeoutExpired:
      if tick(p.pid)==stamp and os.getpgid(p.pid)==p.pid:os.killpg(p.pid,signal.SIGKILL)
     break
   try:p.wait(timeout=35)
   except subprocess.TimeoutExpired:pass
  rc=p.wait()
  put(OPS/(tag+'.end'),dict(pid=p.pid,started=stamp,rc=rc,ended=time.time()))
  if rc:raise RuntimeError('exit '+str(rc)+' see '+str(path))
  if not cpu:
   d=OPS/tag
   assert (OPS/(tag+'.rc')).read_text().strip()==(d/'exit.rc').read_text().strip()=='0' and read(d/'pass.json')['ok']
   assert read(d/'manifest.json')['mode']==cmd[-1]
   assert (d/'source.sha').read_bytes()==Path('source.sha').read_bytes()
   assert read(d/'loaded.json')['same_head']
   if stage=='qual':subprocess.run([sys.executable,'alignment33.py',str(d)],check=True)
   if stage.startswith('wave_') or stage.startswith('aa_'):assert read(d/'pass.json')['n']==128
def loop(stages,fn,final,limit=3):
 for s in stages:
  if (OPS/'ok'/s).exists():continue
  for trial in range(limit):
   tag=s+'-'+str(time.time_ns())
   try:
    result=fn(s,tag)
    if result is False:break
    mark(s,tag);break
   except Exception as ex:
    incident(s,tag,repr(ex));traceback.print_exc()
    if trial<limit-1 and not os.getenv('FAKE33'):time.sleep(8)
  try:final(s)
  except Exception as e:incident(s,'report',repr(e));traceback.print_exc()
def run(s,tag):
 def ok(stage):return (OPS/'ok'/stage).is_file()
 req=[]
 if s=='capture':req=['qual']
 if s=='fit':req=['capture']
 if s.startswith('replay') or s=='smoke':req=['fit']
 if s.startswith('wave_'):req=['replay_'+read('plans/schedule.json')['passes'][int(s.split('_')[1])-1][0]]
 if not all(map(ok,req)):
  incident(s,tag,'missing prerequisites '+str(req));return False
 subprocess.run(['sha256sum','-c','bundle.sha'],stdout=subprocess.DEVNULL,check=True)
 if s.startswith(('replay','wave','smoke')):
  bank=read('frozen/bank.sha');assert len(bank)==96 and all(a.digest(p)==v for p,v in bank.items())
 if s!='fit':wait_gpu(s)
 if s.startswith('wave_') and s=='wave_1' and not ok('smoke'):
  print('full natural warm checks required at every start',flush=True)
 childrun(s,tag,s=='fit')
 if s!='fit':wait_gpu(s)
 subprocess.run([sys.executable,'gate33.py',s,tag],check=True)
def report(s):
 note(s,'checkpoint')
 if s.startswith(('replay','wave','aa','fit')):subprocess.run([sys.executable,'report33.py'],check=True)
def main():
 guard=lock()
 print('controller',os.getpid(),tick(os.getpid()),time.ctime(),flush=True)
 (OPS/'ok').mkdir(exist_ok=True)
 note('setup')
 subprocess.run(['sha256sum','-c','bundle.sha'],stdout=subprocess.DEVNULL,check=True)
 for v in STAGES:
  record=OPS/'ok'/v
  if record.is_file():
   subprocess.run([sys.executable,'gate33.py',v,read(record)['attempt']],check=True)

 try:
  loop(STAGES,run,report)
 finally:
  complete=all((OPS/'ok'/s).is_file() for s in STAGES)
  code=subprocess.call([sys.executable,'report33.py'])
  code+=subprocess.call([sys.executable,'independent33.py'])
  complete=complete and code==0
  note('final','complete' if complete else 'partial')
  subprocess.run([sys.executable,'report33.py'],check=True)
  print('FINAL',complete,flush=True)
  if not complete:sys.exit(1)
if __name__=='__main__':main()
