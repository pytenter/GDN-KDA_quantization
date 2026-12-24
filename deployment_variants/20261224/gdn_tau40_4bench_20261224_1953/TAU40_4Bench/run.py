"""Two single-GPU workers per phase. Use run_all.sh, not the repository pilot launcher."""
from __future__ import annotations
from bridge import *
from concurrent.futures import ThreadPoolExecutor
import time,shutil,fcntl,logging,traceback,datetime,contextlib,signal
from score import finish,audit_phase
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def marker(path,**kw):
    p=path.with_suffix('.next');p.write_bytes(raw(dict(time=stamp(),**kw)));p.replace(path)
def announce(root,scope,state):
    print(stamp(),scope,state,flush=True)
    marker(root/'status.json',phase=scope,state=state)
    if scope in SCOPES:marker(folder(root,scope)/'status.json',state=state)
def invoke(d,name,cmd,soft=False):
    with (d/'ops'/(name+'.log')).open('ab') as log:
        print(stamp(),name,flush=True)
        log.write((stamp()+'\n').encode());log.flush()
        rc=subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT).returncode
    if not soft:need(rc==0,f'{name} failed ({rc}), see {d}/ops/{name}.log')
    return rc
def py(script,*args):return [sys.executable,'-B','code/'+script+'.py',*args]
def launch(root,scope):
    d=folder(root,scope)
    if (d/'COMPLETED.json').exists():
        audit_phase(d,scope)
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
    if not (d/'audit_raw.json').exists():invoke(d,'raw_audit',adapter('audit'))
    audit_phase(d,scope)
    put(d/'COMPLETED.json',dict(audit=digest(d/'audit_raw.json'),scope=scope,requests=COUNTS[scope]))
    announce(root,scope,'DONE')
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true',help='check site and materialize private queues, do not run inference')
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    need(__debug__,'do not disable assertions')
    root=Path(os.environ['RUN']).resolve()
    repo=Path(os.environ['REPO']).resolve()
    need(not root.is_relative_to(PACK),'use a separate private output path outside the package')
    need(not root.is_relative_to(Path(os.environ['PREVIOUS']).resolve()),'do not modify private r2')
    need(sys.version_info>=(3,10),'Python 3.10+')

    need(root.name and all(x.isalnum() or x in '_-.' for x in root.name),'batch name')
    files=verify(repo)
    if root.exists():
        need(a.resume and (root/'identity.json').exists(),'choose a new path, or use --resume for this run only')
    else:
        need(not a.resume,'no batch to resume')
        check_site(files,Path(os.environ['PREVIOUS']).resolve(),Path(os.environ['CT_ORIGIN']).resolve())
        inputs(files)
        root.mkdir(mode=0o700,parents=True)
    with (root/'master.lock').open('a') as lock,(Path.home()/'.tau40-ab4-two4090.lock').open('a') as gpulock:
        for z in (lock,gpulock):fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.update(PY=sys.executable,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        os.environ.pop('PYTHONOPTIMIZE',None)
        try:
            if (root/'DONE.json').exists():
                finish(root);print('Already complete. Verified without relaunching.');return
            need(shutil.disk_usage(root).free>2*1024**3,'disk low')
            stage(root,files)
            if a.prepare_only:announce(root,'both','STAGED');return
            models=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
            need(models==['NVIDIA GeForce RTX 4090']*2,'requires the two original 4090s')
            proc=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
            need(not any(x.strip().isdigit() for x in proc.splitlines()),'occupied GPU, do not terminate existing work')
            for scope in SCOPES:launch(root,scope)
            announce(root,'both','ANALYZING')
            finish(root)
            put(root/'DONE.json',dict(requests=4160,ar=832,speculative=3328,models=2,verified=True,report=digest(root/'tables/REPORT.md')))
            announce(root,'both','COMPLETE')
        except Exception:
            traceback.print_exc()
            announce(root,'both','INCOMPLETE')
            raise
if __name__=='__main__':
    os.umask(0o077);main()
