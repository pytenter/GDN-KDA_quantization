"""Two GPU supervisor for a site-local adapter. Run in a persistent Linux shell, no GPU code here."""
import argparse, fcntl, json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from prepare import sha, dump, check, immutable as create_or_check
def filehash(p):return sha(p.read_bytes())
def status(d,state,**extra):
    tmp=d/'.status.tmp'
    tmp.write_bytes(dump(dict(state=state,time=time.time(),**extra)))
    os.replace(tmp,d/'status.json')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['run','repo','adapter']:
        p.add_argument('--'+arg,type=lambda x:Path(x).resolve(),required=True)
    a=p.parse_args(); d=a.run
    here=Path(__file__).resolve().parent
    lock=(d/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=json.loads((d/'queue.json').read_bytes())
    check(filehash(d/'jobs.csv')==q['jobs_sha256'],'changed plan')
    q['protocol_sha256']=filehash(d/'protocol.json')
    check(filehash(d/'selection.csv')==q['selection_sha256'],'changed subjects')
    check(filehash(d/'private/messages.jsonl')==q['inputs_sha256'],'changed inputs')
    identity={'protocol':q['protocol_sha256'],'queue':filehash(d/'queue.json'),'run_id':d.name,
              'adapter':filehash(a.adapter),'helpers':{x.name:filehash(x) for x in here.glob('*.py')}}
    create_or_check(d/'supervisor.json',dump(identity))
    def execute(stage,card=None):
        cmd=[sys.executable,'-B',str(a.adapter),stage,'--repo',str(a.repo),'--run',str(d)]
        name=stage
        if card is not None:
            cmd+=['--gpu',str(card)]
            name+=str(card)
        with (d/(name+'.log')).open('ab') as out:
            delays=(0,60,180,600) if card is not None else (0,)
            for wait in delays:
                if wait:time.sleep(wait)
                check(filehash(a.adapter)==identity['adapter'],'adapter changed')
                rc=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT).returncode
                if rc==0:return
                if rc!=75:break
            raise RuntimeError(f'{name} returned {rc}, inspect {name}.log')
    def checksums():
        paths=['gpu0.csv','gpu1.csv','audit_raw.json','stats/rates.csv','stats/folds.csv','stats/effects.csv','stats/summary.json',
               'REPORT.md','tables.tex','independent.json','REPRODUCE.md']
        return {f:filehash(d/f) for f in paths}
    done=d/'DONE.json'
    if done.exists():
        check(json.loads(done.read_bytes())==checksums(),'completed outputs changed')
        status(d,'DONE',requests=q['physical'])
        print('Already complete. No new work.')
        return
    stage='preflight'
    try:
        status(d,'PREFLIGHT')
        execute('preflight')
        stage='worker'
        status(d,'RUNNING',expected=q['physical'])
        with ThreadPoolExecutor(max_workers=2) as pool:
            workers=[pool.submit(execute,'worker',g) for g in (0,1)]
            for f in workers:f.result()
        stage='audit'
        status(d,'VERIFYING')
        execute('audit')
        proof=json.loads((d/'audit_raw.json').read_bytes())
        check(proof['run_id']==d.name and proof['protocol']==q['protocol_sha256'],'wrong audit identity')
        check(proof['physical']==q['physical'] and proof['sha256']=={f:filehash(d/f) for f in ['gpu0.csv','gpu1.csv']},'receipt proof')
        check(all(proof[k] is True for k in ('a1_ok','identity_ok','timing_ok','policy_ok','coverage_ok','graph_ok')),'raw audit')
        stage='statistics'
        subprocess.run([sys.executable,'-B',str(here/'score.py'),'--run',str(d)],check=True)
        stage='report'
        status(d,'REPORTING')
        execute('report')
        ind=json.loads((d/'independent.json').read_bytes())
        check(ind['run_id']==d.name and ind['stats_match'] is True,'independent statistics')
        check(all(filehash(d/f)==h for f,h in proof['sha256'].items()),'changed after audit')
        create_or_check(done,dump(checksums()))
        status(d,'DONE',requests=q['physical'])
        print('Completed',q['physical'],'physical requests.')
    except BaseException as e:
        status(d,'INCOMPLETE',stage=stage,reason=str(e))
        raise
if __name__=='__main__':main()
