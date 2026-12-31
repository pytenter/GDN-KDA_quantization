import os,sys,signal,subprocess,time,threading,fcntl,json,datetime
from pathlib import Path
import suite as S
def status(root):
    print('Run',root)
    panel=json.loads((root/'site.json').read_bytes())['panel'] if (root/'site.json').exists() else S.PANEL
    print('panel',panel)
    if (root/'shortlist.json').exists():print('Shortlist',json.loads((root/'shortlist.json').read_bytes())['candidates'])
    for ph,n in {'00_qual':448,'07_tau':3712 if panel=='fast' else 7168,'09_retest':1024}.items():
        seen=[]
        for i in '01':
            seen.append(sum(1 for f in root.glob('deploy/*/out/'+ph+'-*-g'+i+'-*/requests/early:*.json') if not f.name.endswith('.divergence.json')))
        print(ph,'GPU0',seen[0],'GPU1',seen[1],'raw',sum(seen),'/',n,'audited' if (root/ph/'audited.json').exists() else 'pending')
    print('GPU audit:',(root/'QUEUE_AUDITED.json').exists(),'analysis:',(root/'ANALYZED.json').exists())
def telemetry(root,stop):
    with (root/'logs/telemetry.jsonl').open('a') as f:
        while not stop.is_set():
            q={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
            try:
                for k,s in [('gpu','index,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw,power.limit'),('compute-apps','gpu_uuid,pid,used_memory')]:
                    q[k]=subprocess.check_output(['nvidia-smi','--query-'+k+'='+s,'--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
            except Exception as e:q['warning']=str(e)
            print(json.dumps(q),file=f,flush=True)
            stop.wait(10)
def main():
    S.need(__debug__,'assertions required')
    op=sys.argv[1] if len(sys.argv)>1 else 'check'
    if op=='status':return status(Path(sys.argv[2]).resolve())
    import staging,report
    if op=='check':
        import selftest
        return selftest.main()
    S.need(op in ('prepare','run','resume','score'),'unknown command')
    q=S.check();root=Path(os.environ['RUN']).resolve()
    if op=='score':
        S.need((root/'QUEUE_AUDITED.json').is_file(),'GPU audit incomplete')
    else:
        for p in (S.HERE,*[staging.env(k) for k in ('PREVIOUS','CT_ORIGIN','DATA_CACHE','PAPER9','PAPER4')]):
            S.need(not root.is_relative_to(p),'do not write inside archives or the package')
        for k in ('P1','DEV_TOKENS'):
            if os.getenv(k):
                for m in ('9B','4B'):
                    src=Path(os.environ[k].replace('{model}',m)).resolve()
                    S.need(not root.is_relative_to(src.parent if k=='DEV_TOKENS' else src),'keep private inputs separate')
        if op=='resume':S.need((root/'site.json').exists(),'no sealed run here')
        if op=='run':S.need(not (root/'identity.json').exists(),'use resume for an existing run')
        if root.exists() and any(root.iterdir()):
            S.need((root/'.local_tau').exists(),'choose an empty private output directory')
        root.mkdir(exist_ok=True,parents=True,mode=0o700)
        S.write(root/'.local_tau',dict(plan=S.DIGEST))
    lock=(root/'.launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if op=='score':return report.finish(root,score_only=True)
    import selftest
    selftest.main()
    S.need(not os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ['CUDA_VISIBLE_DEVICES'] in ('0,1',','.join(S.devices())),'check GPU assignment; do not override restricted visibility')
    staging.stage(root)
    if op=='prepare':return
    def interrupt(*args):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    stop=threading.Event()
    sampler=threading.Thread(target=telemetry,args=(root,stop),daemon=True);sampler.start()
    try:
        S.run(q,root,S.HERE/'worker.py',root/'site.json')
    finally:
        stop.set();sampler.join(timeout=25)
    report.finish(root)
if __name__=='__main__':main()
