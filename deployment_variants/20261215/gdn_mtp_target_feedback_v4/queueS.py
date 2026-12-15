"""Each independent task holds a device flock via job4. CPU-only admission and controller."""
from pathlib import Path
import subprocess,sys,time,os,json,fcntl,shutil
from datetime import datetime,timezone
from prepare import *
from plan import write
from auditS import audit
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
def job(i,tag,task,controller,runner='onlineS',suite='online',rep=0):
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
        run('inspectS',tag)
    proof=audit(tag,task if suite in ('ar','online') else None)
    assert proof['device']==i and proof['controller']==file_hash(Path(cfg))
    if suite!='ar':assert read(d/'action-parity.json')['passed']
    note('accepted',tag,proof['requests'],round(proof['seconds'],2))

def ready(marker,owner):
    while not Path(marker).is_file():
        f=Path('ops/'+owner+'.queue.exit')
        if f.exists() and f.stat().st_size and int(f.read_text()):raise RuntimeError('upstream failure '+owner)
        time.sleep(15)
def closed(owner):
    marker='ops/'+owner+'.queue.exit'
    ready(marker,owner)
    while not Path(marker).stat().st_size:time.sleep(1)
    if int(Path(marker).read_text()):raise RuntimeError('upstream failure '+owner)
def both(fn):
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fn,[0,1]))
def decouple():
    stage='focus'
    ready('fit/focus/signal.json','p0')
    signal=read(Path('fit/focus/signal.json'))
    assert min(signal['paired_prompts'].values())>=28
    closed('fastprice')
    assert Path('checks/priceS.json').exists()
    if signal['expand']:
        closed('p0')
        def extra(i):
            task=f'extend-r0-g{i}'
            # Extension runs share the already frozen, original train manifest.
            tag='additional'+str(i)
            if not Path('results',tag,'complete.json').exists():
                env={**os.environ,'TASK':task,'RUNNER':'revised_collect'}
                subprocess.run(['bash','src/job4.sh',str(i),tag,'online','--tuning','fit/collection.json','--repeat','0'],env=env,check=True)
            wait(tag);proof=audit(tag)
            assert proof['requests']==32
        both(extra)
        from queueR import work
        stage='enlarged';work(stage,'pilot1','pilot2','additional0','additional1')
    else:
        ready('analysis/focus-controls.csv','p0')
        ready('analysis/focus-M3.csv','p0')
    if not Path('fit/devS.json').exists():
        run('linkS',stage)
        if not Path('fit/selection/trained.json').exists():run('trainS','selection')
        run('evalS','selection')
        run('bundleS','selection','devS')
    assert read(Path('fit/selection/shortlist.json'))['source']==file_hash(Path('fit/devS.json'))
    note('P3-P5',read(Path('fit/selection/shortlist.json')))
def lane(i):
    if i==1:closed('p0')
    job(i,'checkdevS'+str(i),'diagnose','devS',suite='diagnose')
    check=read(Path(f'checks/checkdevS{i}-admission.json'))
    assert check['passed'] and check['covered']['live_decisions']>0
    for rep in (0,1):
        task=f'dev-r{rep}-g{i}';job(i,'new-'+task,task,'devS',rep=rep)
def formal(i):
    freeze=read(Path('fit/freeze.json'))
    if freeze['changed_parent']:job(i,'checkfinalS'+str(i),'diagnose','finalS',suite='diagnose')
    for rep in (0,1,2):
        task=f'test-r{rep}-g{i}'
        for mode in (['ar','online'] if (rep+i)%2==0 else ['online','ar']):
            tag=('ar-' if mode=='ar' else 'new-')+task
            job(i,tag,task,'finalS',suite=mode,rep=rep)
def main():
    for name,h in read(Path('panel2/seal.json')).items():assert file_hash(Path('panel2')/name)==h
    decouple();both(lane)
    run('onlineStatsS','dev');run('freezeS')
    os.environ['PANEL_TASKS']='fit/test-jobs.json'
    f=read(Path('fit/freeze.json'))
    assert f['jobs']==file_hash(Path(os.environ['PANEL_TASKS']))
    note('development frozen',f)
    both(formal)
    run('onlineStatsS','test')
    note('formal closed',read(Path('report/test/audit.json')))
    run('subsetsS')
    run('reportS')
    note('report complete')
    write(Path('ops/finished.json'),dict(formal=f['expected'],sha=file_hash(Path('report/REPORT.md'))))
    Path('ops/v4.exit').write_text('0\n')
if __name__=='__main__':
    with open('ops/controllerS.lock','a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
