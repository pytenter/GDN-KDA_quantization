"""Each independent task holds a device flock via job4. CPU-only admission and controller."""
from pathlib import Path
import subprocess,sys,time,os,json,fcntl,shutil
from datetime import datetime,timezone
from prepare import *
from plan import write
from auditR import audit
from concurrent.futures import ThreadPoolExecutor
def note(kind,*detail):
    doc=dict(time=datetime.now(timezone.utc).isoformat(),stage=kind,detail=detail)
    print(json.dumps(doc),flush=True)
    with open("ops/queue.jsonl","a") as f:f.write(json.dumps(doc)+'\n')
def wait(tag):
    marker=Path('ops')/(tag+'.exit')
    while not marker.exists() or not marker.stat().st_size:time.sleep(10)
    if int(marker.read_text()):raise RuntimeError((tag,marker.read_text()))
def run(name,*args):
    note('cpu',name,*args)
    subprocess.run([sys.executable,'-Bu','src/'+name+'.py',*map(str,args)],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
def job(i,tag,task,controller,runner='onlineR',suite='online',rep=0):
    cfg='fit/'+controller+'.json'
    d=Path('results')/tag
    for trial in range(3):
        if (d/'complete.json').exists():
            wait(tag);break
        if (Path('ops')/(tag+'.start')).exists() and not (Path('ops')/(tag+'.exit')).exists():
            wait(tag);break
        assert shutil.disk_usage('.').free>1400*1024**2
        args=['bash','src/job4.sh',str(i),tag,suite,'--tuning',cfg,'--repeat',str(rep)]
        note('GPU',i,runner,task,trial,args)
        env={**os.environ,'DEVICE':str(i),'RUNNER':runner,'TASK':task,'BREAKDOWN':str(int(suite=='diagnose')),'DIAG_CAP':'200'}
        with open('logs/'+tag+'.main','a') as log:
            rc=subprocess.call(args,stdout=log,stderr=log,env=env)
        if not rc:break
        f=Path('ops')/(tag+'.log')
        last=Path(f.read_text().strip()).read_text(errors='replace')[-10000:] if f.exists() else ''
        note('failure',tag,rc,last[-400:])
        if trial==2 or rc not in (137,143,72) or any(key in last for key in ('Error:', 'Traceback','assertion failed')):raise RuntimeError(tag)
        time.sleep(80+trial*60)
    if suite=='diagnose':
        run('inspectR',tag)
    proof=audit(tag,task if suite in ('ar','online') else None)
    assert proof['device']==i and proof['controller']==file_hash(Path(cfg))
    if suite!='ar':assert read(d/'action-parity.json')['passed']
    note('accepted',tag,proof['requests'],round(proof['seconds'],2))
def controls(i):
    for rep in range(2):
        task=f'dev-r{rep}-g{i}';tag='baseR-'+task
        if i==0 and rep==0:wait(tag)
        job(i,tag,task,'baselineR','onlineBaseR','online',rep)
def pilot():
    wait('pilot2');audit('pilot2')
    a=read(Path('panel/metadata.json'));want={k for k,v in a.items() if v['role']=='pilot'}
    found={}
    for tag in ('pilot1','pilot2'):
        for f in Path('results',tag,'requests').glob('*.json'):
            r=read(f);k=r['key']
            assert k not in found and r['input_sha256']==a[k]['sha'] and r['output_sha256']==ids_hash(r['ids'])
            assert r['rounds_sha256']==file_hash(f.parents[1]/'rounds'/f.name)
            assert r['graph_steps']==r['draft_steps'] and (r['finish']['type']=='stop' or r['output_tokens']==4096)
            found[k]=[tag,file_hash(f)]
    assert len(want)==64 and want==set(found)
    write(Path('checks/p0.json'),found);note('P0',len(found))
def work(title,*tags):
    folder=Path('fit')/title
    run('datasetR',title,*tags);run('reliabilityR',title)
    with ThreadPoolExecutor(max_workers=3) as pool:
        a=pool.submit(run,'mechanismR',title);b=pool.submit(run,'baseCVR',title)
        run('trainR',title,'screen');run('p2R',title);note('P2',title,read(folder/'signal.json'));a.result();b.result()
def launch(stage):
    if stage=='ctrl0':controls(0)
    if stage=='p0':
        pilot()
        with ThreadPoolExecutor(max_workers=2) as pool:
            b=pool.submit(controls,1)
            work('focus','pilot1','pilot2')
            b.result()
if __name__=='__main__':
    stage=sys.argv[1]
    with open('ops/controller-'+stage+'.lock','a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch(stage)
        note('finished',stage)

