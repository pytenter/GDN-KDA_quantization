from lib4 import *
import fcntl,threading,socket,traceback,concurrent.futures
jobs=rows('jobs.csv')
manifest=read('manifest.json')
assert manifest['jobs']==sha('jobs.csv') and manifest['protocol']==sha('protocol.json')
STAGES=['price','cal','panel','gateB','naturalA','naturalB']
def status():
 return {s:[len(paths(s)),sum(x['stage']==s for x in jobs)] for s in STAGES}
def log(*a):print(time.strftime('%FT%TZ',time.gmtime()),*a,flush=True)
if sys.argv[1:]==['status']:
 print(status())
 for p in sorted(Path('ops').glob('*.json')):print(p.name,str(read(p))[:240])
 sys.exit()
lock=open('ops/driver.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
put('ops/owner.json',dict(pid=os.getpid(),start=time.time()))
def watch():
 while True:
  try:
   now=time.time()
   txt=out(['nvidia-smi','--query-gpu=uuid,temperature.gpu,clocks.sm,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'])
   proc=out(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'])
   with open('logs/monitor.jsonl','a') as f:f.write(json.dumps(dict(time=now,gpus=txt,pids=proc))+'\n')
   put('ops/heartbeat.json',dict(time=now,pid=os.getpid(),progress=status()))
  except Exception as e:log('telemetry',str(e))
  time.sleep(12)
def stage(s):
 role=next(j['card'] for j in jobs if j['stage']==s)
 slot=out(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).splitlines().index(manifest['cards'][role]);wd=D/s
 for trial in range(3):
  if (wd/'closed.json').exists() and all(sealed(s,p.stem) for p in paths(s)) and status()[s][0]==status()[s][1]:
   log(s,'already complete');return True
  name='trial_'+str(time.time_ns());op=wd/'ops'/name
  mode='diag' if s in ('price','panel','gateB') else 'live'
  env=dict(os.environ,SLOT=str(slot),P2_GPU_UUID=manifest['cards'][role],P4_ROLE=role,P4_STAGE=s)
  env.pop("SPARE_UUID",None)
  for port in range(44110+slot*80,44170+slot*80):
   with socket.socket() as sock:
    try:sock.bind(('127.0.0.1',port))
    except OSError:continue
    env['P4_PORT']=str(port);break
  assert all(sha(wd/'src'/n)==v for n,v in read(wd/'sources.json').items())
  with (wd/'ops'/(name+'.log')).open('w') as logf:
   cmd=['bash','src/single.sh',name,'B',mode]
   p=sp.Popen(cmd,cwd=wd,env=env,stdout=logf,stderr=sp.STDOUT)
   v=dict(name=name,start=time.time(),role=role,pid=p.pid,cmd=cmd,port=port,source=sha(wd/'sources.json'),protocol=manifest['protocol'])
   log('start',s,name,p.pid)
   def update():
    put('ops/'+s+'.json',v);put(wd/'ops'/(name+'.json'),v)
   update();rc=p.wait();v.update(end=time.time(),rc=rc);update()
  log('exit',s,rc,status()[s])
  if rc==0:
   verify_engine(op,role,True)
   assert status()[s][0]==status()[s][1] and all(sealed(s,p.stem) for p in paths(s))
   put(wd/'closed.json',v);return True
  msg=(op/'engine.log').read_text(errors='replace')[-16000:] if (op/'engine.log').exists() else ''
  if not any(t in msg for t in ('Address already in use','CUDA out of memory','ConnectionResetError','BrokenPipeError','Resource temporarily unavailable')):break
  time.sleep(25)
 return False
def pair(*chains):
 def run(tasks):
  for s in tasks:
   if not stage(s):return False
  return True
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  fs=[ex.submit(run,c) for c in chains]
  return all([f.result() for f in fs])
def require(p):
 while not Path(p).exists():time.sleep(10)
def cpu(*cmd):
 log('cpu',cmd);sp.run([sys.executable,'-B',*cmd],check=True)
def main():
 threading.Thread(target=watch,daemon=True).start()
 if not pair(['price'],['cal']):raise RuntimeError('collection failed')
 require('ops/fit_ready')
 cpu('train43.py')
 if not pair(['panel','naturalA'],['gateB','naturalB']):raise RuntimeError('evaluation failed')
 log('completed all GPU stages')
 put('ops/gpu_done.json',status())
 require('ops/report_ready')
 cpu('finish.py','verify')
 cpu('finish.py','report')
 log('verified')
if __name__=='__main__':main()
