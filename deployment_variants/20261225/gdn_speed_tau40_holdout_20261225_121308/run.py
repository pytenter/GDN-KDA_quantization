"""Two single-GPU workers per phase. Use run_all.sh, not the repository pilot launcher."""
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

def invoke(d,name,cmd,soft=False):
    with (d/'ops'/(name+'.log')).open('ab') as log:
        print(stamp(),name,flush=True)
        log.write((stamp()+'\n').encode());log.flush()
        rc=subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT).returncode
    if not soft:need(rc==0,f'{name} failed ({rc}), see {d}/ops/{name}.log')
    return rc
def py(script,*args):return [sys.executable,'-B','code/'+script+'.py',*args]
def launch(root,scope):
    d=root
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
    put(d/'COMPLETED.json',dict(audit=digest(d/'audit_raw.json'),scope=scope,requests=1024))
    announce(root,scope,'RAW_CHECKED')
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true',help='check site and materialize private queues, do not run inference')
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    need(__debug__,'do not disable assertions')
    root=Path(os.environ['RUN']).resolve()
    need(not root.is_relative_to(PACK),'use a separate private output path outside the package')
    need(not root.is_relative_to(Path(os.environ['PREVIOUS']).resolve()),'do not modify private r2')
    need(sys.version_info>=(3,10),'Python 3.10+')

    need(root!=PACK and str(root)==os.environ['RUN'],'RUN must be the resolved absolute path')
    need(root.name and all(x.isalnum() or x in '_-.' for x in root.name),'batch name')
    verify()
    if root.exists():
        need(a.resume and ((root/'identity.json').exists() or set(p.name for p in root.iterdir()) <= {'master.lock','status.json'}),'choose a new path, or use --resume for this run only')
    else:
        need(not a.resume,'no batch to resume')
        check_site(Path(os.environ['PREVIOUS']).resolve(),Path(os.environ['CT_ORIGIN']).resolve())
        root.mkdir(mode=0o700,parents=True)
    with (root/'master.lock').open('a') as lock,(Path.home()/'.tau40-ab4-two4090.lock').open('a') as gpulock:
        for z in (lock,gpulock):fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.update(PY=sys.executable,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        os.environ.pop('PYTHONOPTIMIZE',None)
        try:
            if (root/'DONE.json').exists():
                verify_done(root)
                print('Already complete. Verified without relaunching.');return
            need(shutil.disk_usage(root).free>4*1024**3,'disk low')
            stage(root)
            if a.prepare_only:announce(root,'speed','STAGED');return
            if (root/'COMPLETED.json').exists():
                launch(root,'speed')
            else:
                models=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
                need(models==['NVIDIA GeForce RTX 4090']*2,'requires the two original 4090s')
                proc=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
                need(not any(x.strip().isdigit() for x in proc.splitlines()),'occupied GPU, do not terminate existing work')
                launch(root,'speed')
            announce(root,'speed','ANALYZING')
            finish(root)
            put(root/'DONE.json',dict(requests=1024,ar=128,speculative=896,bundle=digest(root/'SPEED_TAU40_Results.zip'),models=2,verified=True,report=digest(root/'tables/REPORT.md')))
            announce(root,'speed','COMPLETE')
        except Exception:
            traceback.print_exc()
            announce(root,'speed','INCOMPLETE')
            raise
if __name__=='__main__':
    os.umask(0o077);main()
