"""Two single-GPU workers per phase. Use run_all.sh, two independent benchmark phases."""
from __future__ import annotations
from bridge import *
from concurrent.futures import ThreadPoolExecutor
import time,shutil,fcntl,logging,traceback,datetime,contextlib,signal
from score import finish,check_records,verify_done
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def marker(path,**kw):
    p=path.with_suffix('.next');p.write_bytes(raw(dict(time=stamp(),**kw)));p.replace(path)
def announce(root,scope,state):
    print(stamp(),scope,state,flush=True)
    marker(root/'status.json',phase=scope,state=state)
    if scope in SCOPES:marker(root/scope/'status.json',phase=scope,state=state)

def invoke(d,name,cmd,soft=False):
    with (d/'ops'/(name+'.log')).open('ab') as log:
        print(stamp(),name,flush=True)
        log.write((stamp()+'\n').encode());log.flush()
        rc=subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT).returncode
    if not soft:need(rc==0,f'{name} failed ({rc}), see {d}/ops/{name}.log')
    return rc
def py(script,*args):return [sys.executable,'-B','code/'+script+'.py',*args]
def launch(root,scope):
    d=root/scope
    if (d/'COMPLETED.json').exists():
        check_records(d)
        need(rd(d/'COMPLETED.json')['audit']==digest(d/'audit_raw.json'),'prior audit changed')
        print('Verified and skipped completed phase',scope,flush=True);return
    def adapter(mode,*args):
        return py('adapter',mode,'--repo',str(d),'--run',str(d),*args)
    def worker(i):
        for attempt,delay in enumerate((0,60,180)):
            if delay:time.sleep(delay)
            need(not list((d/'deploy').glob('*/out/*/*.divergence.json')),'token mismatch')
            rc=invoke(d,'worker'+str(i),adapter('worker','--gpu',str(i)),True)
            if rc==0:return
            if rc!=75:break
        raise RuntimeError(f'worker {i} failed, preserve logs in {d}/ops')
    announce(root,scope,'QUALIFYING')
    invoke(d,'weights',['bash','ops/verify.sh'])
    invoke(d,'qualification',['bash','code/startqual.sh'])
    invoke(d,'qualification_audit',py('audit'))
    invoke(d,'preflight',adapter('preflight'))
    announce(root,scope,'RUNNING')
    with (d/'ops/progress.jsonl').open('ab') as out,(d/'ops/progress_error.log').open('ab') as err:
        mon=subprocess.Popen(py('progress'),stdout=out,stderr=err,cwd=d)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks=[pool.submit(worker,i) for i in [0,1]]
                for result in tasks:result.result()
        finally:
            if mon.poll() is None:mon.terminate()
            mon.wait()
    announce(root,scope,'VERIFYING')
    invoke(d,'raw_audit',adapter('audit'))
    check_records(d)
    put(d/'COMPLETED.json',dict(audit=digest(d/'audit_raw.json'),scope=scope,requests=rd(d/"queue.json")["physical"]))
    announce(root,scope,'RAW_CHECKED')
def main():
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--prepare-only',action='store_true')
 p.add_argument('--resume',action='store_true')
 a=p.parse_args()
 need(__debug__ and sys.version_info>=(3,10),'use original Python, unoptimized')
 root=Path(os.environ['RUN']).resolve()
 need(str(root)==os.environ['RUN'] and root.name and all(ch.isalnum() or ch in '_-.' for ch in root.name),'use a resolved absolute RUN path and simple basename')
 for path in [PACK]+[Path(os.environ[k]).resolve() for k in ('PREVIOUS','CT_ORIGIN','P2_DIR','SPEED_DIR','DATA_CACHE') if os.getenv(k)]:
  need(not root.is_relative_to(path),'new RUN must be outside source paths')
 verify()
 if root.exists():
  need(a.resume and ((root/'identity.json').exists() or set(x.name for x in root.iterdir())<={'master.lock','status.json'}),'use a new path or --resume')
 else:
  need(not a.resume,'no previous run')
  root.mkdir(mode=0o700,parents=True)
 with (root/'master.lock').open('a') as lock,(Path.home()/'.tau40-ab4-two4090.lock').open('a') as shared:
  for z in (lock,shared):fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB)
  os.environ.update(PY=sys.executable,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  os.environ.pop('PYTHONOPTIMIZE',None)
  arms=ARMS
  if (root/'identity.json').is_file():
   identity=rd(root/'identity.json')
   need(identity['package']==digest(PACK/'CHECKSUMS.sha256'),'source changed')
   frozen=tuple(identity['arms'])
   need(frozen==ARMS,'cannot change campaign')
   arms=frozen
  if (root/'DONE.json').exists():
   verify_done(root);print('Verified, no relaunch');return
  try:
   need(not list(root.glob('*/deploy/*/out/*/*.divergence.json')),'AR mismatch preserved. Do not resume this campaign.')
   announce(root,'formal','STAGING')
   if not (root/'prepared.json').exists():need(shutil.disk_usage(root).free>12*1024**3,'low disk before launch')
   stage(root)
   if a.prepare_only:
    announce(root,'formal','STAGED');return
   cards=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
   need(cards==['NVIDIA GeForce RTX 4090']*2,'need original two ordinary 4090 cards')
   for scope in SCOPES:
    d=root/scope
    if not (d/'COMPLETED.json').exists():
     pid=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
     need(not any(x.strip().isdigit() for x in pid.splitlines()),'4090 busy, do not kill other jobs')
    announce(root,scope,'ACTIVE')
    launch(root,scope)
   announce(root,'formal','ANALYZING')
   finish(root)
   announce(root,'formal','COMPLETE')
  except BaseException:
   traceback.print_exc();announce(root,'formal','INCOMPLETE');raise
if __name__=='__main__':
 os.umask(0o077)
 main()
