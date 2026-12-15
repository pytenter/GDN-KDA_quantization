"""Single launch owner. No changes to an external GPU job, no SSH dependence."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from prepare import read,file_hash,DATASETS
from plan import write
from audit3 import audit
from threading import Thread,Event,Lock
import os,sys,subprocess,time,traceback,fcntl,shutil,hashlib,csv,json
ops=Path('ops');out=Path('results');tasks=read(Path('panel/tasks.json'))
stop=Event();lock=Lock();running={};status=ops/'status.json'
def utc():return datetime.now(timezone.utc).isoformat()
def note(event,**kw):
    with lock:
        line=dict(time=utc(),event=event,**kw)
        print(json.dumps(line),flush=True)
        with open(ops/'events.jsonl','a') as h:h.write(json.dumps(line)+'\n')
def record():
    while not stop.is_set():
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,temperature.gpu,power.draw,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
            samples=list(csv.reader(raw.splitlines()))
            with lock:now=running.copy()
            tasks={}
            for i,v in now.items():
                d=out/v['tag'];files=list((d/'requests').glob('*.json'))
                info=dict(**v,count=len(files))
                if (d/'manifest.json').exists():
                    m=read(d/'manifest.json')
                    info.update(target=sum(len(m['per_group'][c['group']]) for c in m['cases']),code=m['code_sha256'])
                info['last']=max([p.stat().st_mtime for p in files]+[v['start']])
                info['age_s']=time.time()-info['last']
                tasks[i]=info
            row=dict(utc=utc(),tasks=tasks,gpu=samples,free_gib=shutil.disk_usage('.').free/2**30)
            write(status,row)
            with open(ops/'telemetry.jsonl','a') as f:f.write(json.dumps(row)+'\n')
        except Exception as exc:note('telemetry problem',detail=str(exc))
        stop.wait(45)
def runexec(args,**kw):
    note('command',argv=args)
    subprocess.run(args,check=True,**kw)
def check(tag,task=None):
    d=out/tag
    proof=audit(tag,task)
    if task and read(d/'manifest.json')['suite']!='ar':
        assert read(d/'action-parity.json')['passed']
    return proof
def job(i,tag,suite,cfg,task=None):
    rep=tasks[task]['rep'] if task else 0
    if not (out/tag/'complete.json').exists():
        args=['bash','src/job3.sh',str(i),tag,suite,'--tuning',cfg,'--repeat',str(rep)]
        for attempt in range(3):
            if shutil.disk_usage('.').free<1600*1024**2:raise RuntimeError('workspace low on free space')
            env={**os.environ,'DEVICE':str(i),'QUAL_CAP':'180'}
            if task:env['TASK']=task
            note('start',device=i,tag=tag,attempt=attempt,argv=args,task=task)
            p=subprocess.Popen(args,env=env)
            with lock:running[i]=dict(tag=tag,pid=p.pid,start=time.time())
            rc=p.wait()
            with lock:running.pop(i,None)
            if not rc:break
            f=ops/(tag+'.log');s=Path(f.read_text().strip()).read_text(errors='replace')[-10000:] if f.exists() else ''
            note('failed',tag=tag,returncode=rc,tail=s[-900:])
            transient=rc in [72,137,143] or any(k in s for k in ('out of memory','OOM','ConnectionResetError','Address already in use','TimeoutError','BrokenPipeError','NCCL error'))
            if any(s1 in s for s1 in ('AssertionError','ValueError','KeyError','TypeError','IndexError','AttributeError')):transient=False
            if not transient or attempt==2:raise RuntimeError('review '+tag)
            time.sleep(90+60*attempt)
    p=check(tag,task)
    assert p['controller']==file_hash(Path(cfg)) and p['device']==i
    note('verified',device=i,tag=tag,requests=p['requests'],seconds=p['seconds'])
def parallel(fn):
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fn,(0,1)))
def phase(name,part,cfg):
    def lane(i):
        for rep in range(2 if part=='dev' else 3):
            key=f'{part}-r{rep}-g{i}'
            if part=='dev':job(i,name+'-'+key,'online',cfg,key)
            else:
                for mode in (['ar','online'] if (rep+i)%2==0 else ['online','ar']):
                    job(i,mode+'-'+key,mode,cfg,key)
    parallel(lane)
    note('phase closed',stage=name,dataset=part)
def preflight():
    for name,h in read(Path('panel/seal.json')).items():assert file_hash(Path('panel')/name)==h
    for t in ('predict','min','sweep','ablation'):assert (ops/(t+'.exit')).read_text().strip()=='0'
    for tag in ('gate0','cost1','gate1','parts0'):
        while not (ops/(tag+'.exit')).exists():
            if not (ops/(tag+'.start')).exists() or time.time()-(ops/(tag+'.start')).stat().st_mtime>3200:raise RuntimeError('unfinished '+tag)
            stop.wait(15)
        z=check(tag)
        if tag.startswith('gate'):
            assert all(z['coverage'][f'k{k}-accept{a}'] for k in (1,2) for a in range(k+1))
            assert all(z['coverage'][f'flush{k}'] for k in (1,2))
            if tag=='gate1': assert z['stops'].get('stop',0)>0
        if tag=='parts0':
            for g in DATASETS:assert len(read(out/tag/'parts'/(g+'.json'))['trials'])==640
    h=read(out/'gate0/manifest.json');j=read(out/'gate1/manifest.json')
    assert h['gpu_uuid']!=j['gpu_uuid'] and all(h[k]==j[k] for k in ('sglang','torch','triton','cuda','model'))
    note('both GPUs qualified')
def main():
    runlock=open(ops/'driver.lock','a')
    fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    watcher=Thread(target=record,daemon=True);watcher.start()
    try:
        preflight()
        phase('screen','dev','fit/dev-controller.json')
        if not Path('fit/control-controller.json').exists():runexec([sys.executable,'-B','src/freeze_control3.py','match'])
        phase('controls','dev','fit/control-controller.json')
        if not Path('fit/final-controller.json').exists():runexec([sys.executable,'-B','src/freeze_control3.py','final'])
        cfg='fit/final-controller.json'
        # Use different devices for a short action check and separate component diagnostics.
        parallel(lambda i:job(i,'finaldiag'+str(i),'qualify' if i==0 else 'diagnose',cfg))
        for scope in ('core','extend'):
            phase('test',scope,cfg)
            runexec([sys.executable,'-B','src/stat3.py',scope])
        runexec([sys.executable,'-B','src/report3.py','all'])
        note('all stages complete')
    except BaseException as err:
        note('stopped safely',reason=repr(err));raise
    finally:stop.set();watcher.join(timeout=22)
if __name__=='__main__':main()
