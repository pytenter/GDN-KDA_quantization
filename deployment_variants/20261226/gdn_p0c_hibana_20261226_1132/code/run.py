from design import *
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,contextmanager
import sys,fcntl,traceback,subprocess,time,shutil,gzip,zipfile,tempfile,datetime,argparse
import build,audit
os.umask(0o077)
def event(root,step,**details):
    rec=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=step,**details)
    print(json.dumps(rec),flush=True)
    with (root/'events.jsonl').open('ab') as f:f.write(raw(rec))

def ready(root,i,uuid):
    for j in range(120):
        assert build.device(i,'uuid')==uuid
        pid=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if not pid and int(build.device(i,'memory.used').split()[0])<256:return
        if j%10==0:event(root,'WAIT_BUSY',gpu=i)
        time.sleep(30)
    raise RuntimeError('requested GPU remains busy; no migration')
def run_block(root,b,env,freeze,verify_only):
    i=b['gpu'];m=b['model'];stage=b['stage'];tag=b['tag']
    d=root/'deploy'/m/'out'/tag
    log=root/'logs'/(tag+'.log')
    if not (d/'complete.json').exists():
        assert not verify_only,'raw block incomplete'
        for attempt in range(3):
            assert not list(root.glob('deploy/*/out/*/*.divergence.json'))
            assert shutil.disk_usage(root).free>1024**3
            if d.exists():audit.check(root,b,env,freeze,partial=True)
            ready(root,i,env['devices'][i])
            event(root,'START',tag=tag,requests=len(b['jobs']),attempt=attempt)
            with log.open('ab') as f:
                cmd=['bash',str(HERE/'worker.sh'),str(i),m,tag,b['ar'],b['backend'],stage,str(cap(stage))]
                code=subprocess.run(cmd,env=dict(os.environ,P0_UUID=env['devices'][i]),stdout=f,stderr=subprocess.STDOUT).returncode
            if code==0:break
            assert not list(d.glob('*.divergence.json')),'token divergence. Preserve this RUN.'
            tail=log.read_bytes()[-4096:]
            if attempt==2 or (code not in (-15,143,72) and not any(x in tail for x in (b'Connection reset by peer',b'BrokenPipeError',b'Timed out'))):
                raise RuntimeError('engine exit '+str(code)+', see '+str(log))
            time.sleep((60,180)[attempt])
    data,proof=audit.check(root,b,env,freeze)
    save(root/'checks'/(tag+'.json'),dict(rows=h(csvb(data)),proof=proof))
    event(root,'VERIFIED',tag=tag,count=len(data))
    return data
def work(root,site,env,verify_only):
    freeze=None
    for stage in scope(site):
        assert not list(root.glob('deploy/*/out/*/*.divergence.json'))
        tasks=grid(site,stage,freeze)
        save(root/'checks'/(stage+'.csv'),csvb([x for b in tasks for x in b['jobs']]))
        for b in tasks:build.bind(root,b,freeze)
        def lane(i):
            out=[]
            for b in tasks:
                if b['gpu']==i:out.extend(run_block(root,b,env,freeze,verify_only))
            return out
        with ThreadPoolExecutor(max_workers=len(gpus(site))) as pool:
            rows0=sum(pool.map(lane,gpus(site)),[])
        if stage=='diag':audit.check_diagnostic_pairs(root,tasks)
        if stage=='dev':
            freeze=calibrate(site,rows0)
            save(root/'freeze.json',dict(decision=freeze,dev=h(csvb(rows0))))
            event(root,'FROZEN',selection=freeze)
        event(root,'STAGE_OK',stage=stage,requests=len(rows0))
    return freeze

def package(root,site,env,freeze):
    # Regenerate from private receipts, not from the progress or controller logs.
    tmp=Path(tempfile.mkdtemp(dir=root,prefix='.report-'))
    data=[];proofs=[];public='P0_'+site+'_results'
    with ExitStack() as stack:
        wr={}
        for key,cols in [('rounds','job_id idx before after k accepted width decisions actions wall_ns sync_ns switch_ns extended feedback_read q c pick_ns flush candidates_hash gdn_ms attn_ms verify_ms draft_ms extend_ms'),('packets','job_id packet tokens offset')]:
            # Freeze gzip metadata so independent audits generate identical files.
            stream=stack.enter_context(gzip.GzipFile(filename=str(tmp/(key+'.csv.gz')),mode='wb',mtime=0,compresslevel=5))
            t=stack.enter_context(io.TextIOWrapper(stream,encoding='utf-8',newline=''))
            wr[key]=csv.writer(t,lineterminator='\n');wr[key].writerow(cols.split())
        for stage in scope(site):
            for b in grid(site,stage,freeze):
                d,pr=audit.check(root,b,env,freeze,writer=wr)
                assert rd(root/'checks'/(b['tag']+'.json'))==dict(rows=h(csvb(d)),proof=pr)
                data+=d;proofs.append(pr)
    save(tmp/'requests.csv',csvb(data))
    save(tmp/'evidence.json',proofs)
    save(tmp/'run.json',dict(site=site,selection=freeze,reference=REV,protocol=sha(root/'protocol.json'),versions=env['versions'],
          driver=env['driver'],package=env['package'],compact=env['compact'],timings=len(data),bootstrap=B))
    for name in ['design.py','recompute.py']:shutil.copyfile(HERE/name,tmp/name)
    shutil.copytree(HERE/'data',tmp/'data')
    subprocess.run([sys.executable,'-B','recompute.py','--make'],cwd=tmp,check=True)
    files=sorted(p for p in tmp.rglob('*') if p.is_file())
    save(tmp/'CHECKSUMS.sha256',''.join(sha(p)+'  '+str(p.relative_to(tmp))+'\n' for p in files).encode())
    subprocess.run([sys.executable,'-B','recompute.py'],cwd=tmp,check=True)
    dest=root/public
    if dest.exists():
        assert sha(dest/'CHECKSUMS.sha256')==sha(tmp/'CHECKSUMS.sha256')
        subprocess.run(['sha256sum','--quiet','-c','CHECKSUMS.sha256'],cwd=dest,check=True)
    else:tmp.rename(dest)
    archive=root/(public+'.zip')
    if not archive.exists():
        t=archive.with_suffix('.part')
        with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(dest.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(root))
        t.replace(archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())=={str(f.relative_to(root)) for f in dest.rglob('*') if f.is_file()}
        for f in z.namelist():assert h(z.read(f))==sha(root/f)
    save(root/'DONE.json',dict(verified=True,site=site,archive=archive.name,sha256=sha(archive),counts=dict(collections.Counter(x['stage'] for x in data)),report=sha(dest/'REPORT.md')))
    event(root,'DONE',archive=archive.name)
def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    for k in ['prepare','resume','audit']:group.add_argument('--'+k,action='store_true')
    args=p.parse_args()
    assert __debug__ and sys.version_info>=(3,10)
    site=os.environ['P0_SITE'];root=Path(os.environ['RUN'])
    assert root.is_absolute() and root.resolve()==root and root.name
    assert root.exists()==bool(args.resume or args.audit),'New RUN required or use --resume / --audit'
    if not root.exists():root.mkdir(mode=0o700,parents=True)
    assert root.is_dir() and not root.is_symlink()
    with ExitStack() as stack:
        for lock in [root/'master.lock']+[Path('/tmp')/('gdn-replay-long-gpu%d.lock'%i) for i in gpus(site)]:
            f=stack.enter_context(lock.open('a'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for x in ('checks','private','logs','deploy'): (root/x).mkdir(exist_ok=True)
        try:
            if not (args.resume or args.audit):assert shutil.disk_usage(root).free>12*1024**3,'free space below 12 GiB'
            event(root,'CHECKING',site=site)
            env=build.source_run(root,site)
            if args.prepare:event(root,'PREPARED');return
            if (root/'DONE.json').exists() and not args.audit:
                d=rd(root/'DONE.json')
                assert d['verified'] and d['sha256']==sha(root/d['archive'])
                print('Already complete, --audit for raw recheck.');return
            freeze=work(root,site,env,args.audit)
            event(root,'ASSEMBLE')
            package(root,site,env,freeze)
        except BaseException:
            event(root,'INCOMPLETE');raise
if __name__=='__main__':main()
