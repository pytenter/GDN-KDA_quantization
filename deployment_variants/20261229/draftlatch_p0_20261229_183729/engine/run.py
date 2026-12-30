from design import *
import subprocess,shutil,sys,fcntl,gzip,time,traceback,tempfile,socket,zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import audit,prepare_run as prep,fit,score
import cohost
stop=Event()
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def ready(g):
    streak=0
    while not stop.is_set():
        state=cohost.safely(g)
        ports=True
        for p in (0,10):
            with socket.socket() as s:
                try:s.bind(('127.0.0.1',int(os.environ['DL_PORT'])+g+p))
                except OSError:ports=False
        streak=streak+1 if ports and state=='ready' else 0
        if streak>=5:return
        if not streak:log('Waiting for GPU or port',g,state,ports)
        stop.wait(2 if streak else 15)
    raise RuntimeError('peer failed')
def run_one(root,env,stage,g,m,ar):
    t=prep.bind(root,m,stage,g,ar)
    lab=tag(stage,g,ar);w=root/'deploy'/m;d=w/'out'/lab
    if not (d/'complete.json').exists():
        for attempt in range(3):
            if stop.is_set():raise RuntimeError('peer failed')
            partial=audit.check(root,m,g,stage,ar,env,t,True)
            if stage in ('main','qual'):
                assert (root/'refit.sha256').read_text().strip()==t['refit']==sha(root/'refit.json')
            assert sha(w/'engine.sha256')==env['models'][m]['pack']
            assert sha(HERE/'CHECKSUMS.sha256')==env['package']
            subprocess.run(['sha256sum','--quiet','-c','CHECKSUMS.sha256'],cwd=HERE,check=True)
            assert shutil.disk_usage(root).free>1024**3
            card=PHYSICAL[m]
            ready(card)
            logfile=root/'logs'/(m+'-'+lab+'-'+str(time.time_ns())+'.log')
            log('start',lab,m,'physical GPU',card,'resume',len(partial),'/',len(t['jobs']),logfile)
            with logfile.open('wb') as f:
                rc=cohost.supervise(['bash',str(HERE/'worker.sh'),str(card),m,lab,ref(stage,g),stage,mode(stage,ar),str(limit(stage)),env['devices'][card],str(root)],f,card,root)
            if not rc:break
            tail=logfile.read_bytes()[-24576:]
            transient=any(k in tail for k in (b'Connection reset',b'BrokenPipeError',b'Timed out',b'Address already in use'))
            if attempt==2 or not transient or list(d.glob('*.divergence.json')) or any(x in tail for x in (b'AssertionError',b'out of memory',b'CUDA error',b'AR mismatch')):
                raise RuntimeError(f'{m} {lab} rc={rc}, see {logfile}')
            stop.wait(20)
    data=audit.check(root,m,g,stage,ar,env,t)
    save(root/'checks'/(m+'_'+lab+'.json'),dict(n=len(data),digest=h(raw(data)),manifest=sha(d/'manifest.json')))
    log('verified',lab,m,len(data))
def worker(root,env,m):
    card=PHYSICAL[m]
    try:
        # Keep both original panels and original within-panel order on one physical GPU.
        for stage in ('qual','main','cost','profile'):
            for g in (0,1):
                for _,ar in phases(stage):
                    run_one(root,env,stage,g,m,ar)
            log(m,'verified',stage,'on physical GPU',card)
        checks={s:sum(rd(root/'checks'/(m+'_'+tag(s,g,a)+'.json'))['n']
                        for g in (0,1) for _,a in phases(s)) for s in ('qual','main','cost','profile')}
        assert checks==dict(qual=132,main=1088,cost=528,profile=64)
        save(root/('GPU%d_CHECKED.json'%card),dict(model=m,physical=card,stages=checks,protocol=sha(root/'protocol.json')))
    except BaseException as e:
        save(root/('GPU%d_ERROR.json'%card),dict(error=str(e),at=time.time(),trace=traceback.format_exc()),replace=True)
        log(m,'branch failed. Retaining evidence and allowing independent peer to finish.',type(e).__name__)
        raise
def dual(root,env):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,root,env,m) for m in MODELS]
        for f in futures:f.result()
def release(root,env):
    data=[]
    with tempfile.TemporaryDirectory(dir=root,prefix='report_') as p:
        dest=Path(p)
        with gzip.open(dest/'rounds.csv.gz','wt',newline='') as stream:
            out=csv.writer(stream)
            out.writerow('job_id index before k accepted actual_output calls forced_cap wait_ns switch_ns wall_ns'.split())
            for stage in ('qual','main','cost','profile'):
                for m,g in itertools.product(MODELS,[0,1]):
                    for _,a in phases(stage):
                        t=prep.bind(root,m,stage,g,a)
                        block=audit.check(root,m,g,stage,a,env,t,writer=out)
                        assert rd(root/'checks'/(m+'_'+tag(stage,g,a)+'.json'))['digest']==h(raw(block))
                        data+=block
        save(dest/'requests.csv',csvb(data))
        train_info=rd(root/'refit.json')['info']
        save(dest/'run_info.json',dict(versions=env['versions'],repo=REV,protocol=sha(root/'protocol.json'),
            refit=train_info,refit_hash=sha(root/'refit.json'),seed=1,bootstrap=446,gpu='2 x RTX 4090, TP1 BS1',models=MODELS,physical_gpu=PHYSICAL,paired_strata='original panel shard, not a second physical GPU',
            workload='reused SPEED-Bench open_books, 32 per band, cap 4096',dev='8 per band for matched cost, cap 512',
            summary=dict(CounterByStage= dict(collections.Counter(v['stage'] for v in data))),
            policies={m:env['models'][m]['heads'] for m in MODELS},verified_ids=True,
            scope='exact IDs, stop, input, trajectory and graph checks performed privately. No raw tokens exported.'))
        for fn in ('design.py','score.py','PROTOCOL.zh.md','AUDIT.zh.md','data/dev.csv','data/speed.csv','data/depth.csv','data/cost.csv'):
            save(dest/fn,(HERE/fn).read_bytes())
        save(dest/'historical_depth.csv',csvb(history()))
        score.compute(dest)
        save(dest/'SHA256SUMS',''.join(sha(f)+'  '+str(f.relative_to(dest))+'\n' for f in sorted(dest.rglob('*')) if f.is_file()).encode())
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=dest,check=True)
        subprocess.run([sys.executable,'-B','score.py'],cwd=dest,check=True)
        z=root/'DraftLatch_P0_Results.zip'
        with zipfile.ZipFile(z.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as f:
            for item in sorted(dest.rglob('*')):
                if item.is_file():f.write(item,'DraftLatch_P0_Results/'+str(item.relative_to(dest)))
        with zipfile.ZipFile(z.with_suffix('.tmp')) as f:assert f.testzip() is None
        z.with_suffix('.tmp').replace(z)
        save(root/'REPORT.zh.md',(dest/'REPORT.zh.md').read_bytes())
        save(root/'DONE.json',dict(verified=True,routing=PHYSICAL,main=2176,cost=1056,profile=128,qual=264,
            extra_collection=64 if env['dev_source']=='collect' else 0,zip_sha256=sha(z),file=z.name,
            requests=3624+64*(env['dev_source']=='collect'),per_gpu=1812+32*(env['dev_source']=='collect'),
            speculative_matches=3456+32*(env['dev_source']=='collect')))
        log('PASS',z)
def main():
    assert __debug__ and sys.flags.optimize==0
    if '--check' in sys.argv:
        with tempfile.TemporaryDirectory(dir=os.environ['RUNS']) as d:
            env=prep.stage(Path(d))
            log('Preflight only. No GPU execution.',env['dev_source'])
        return
    root=Path(os.environ['RUN'])
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=(Path(os.environ['RUNS'])/'.draftlatch_p0_4090_01.lock').open('a')
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'DONE.json').exists():
            d=rd(root/'DONE.json')
            assert d['verified'] and sha(root/d['file'])==d['zip_sha256'];log('already complete');return
        save(root/'START.json',dict(pid=os.getpid(),start=time.time()),replace=True)
        try:
            for t in ('logs','checks','deploy'):(root/t).mkdir(exist_ok=True)
            env=prep.stage(root)
            assert env['dev_source'] in ('p1','p01')
            dual(root,env)
            release(root,env)
        except BaseException as e:
            save(root/'FAILED.json',dict(error=str(e),at=time.time(),trace=traceback.format_exc()),replace=True)
            raise
if __name__=='__main__':main()

