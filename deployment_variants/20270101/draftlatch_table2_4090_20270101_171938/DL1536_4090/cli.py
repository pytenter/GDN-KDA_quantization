import os,sys,signal,subprocess,time,threading,fcntl,json,datetime
from pathlib import Path
import suite as S
def status(root):
    print('Run',root)
    for ph,n in S.STAGES.items():
        seen=[]
        for i in '01':
            seen.append(sum(1 for f in root.glob('deploy/*/out/'+ph+'-*-g'+i+'-*/requests/early:*.json') if not f.name.endswith('.divergence.json')))
        print(ph,'GPU0',seen[0],'GPU1',seen[1],'raw',sum(seen),'/',n,'audited' if (root/ph/'audited.json').exists() else 'pending')

    for card,m in S.CARDS.items():
        for ph in S.STAGES:
            paths=root.glob('deploy/'+m+'/out/'+ph+'-*-g'+card+'-*/requests/early:*.json')
            counts={}
            for f in paths:
                if f.name.endswith('.divergence.json'):continue
                arm=f.stem.split(':')[-2]
                counts[arm]=counts.get(arm,0)+1
            if counts:print('  ',m,ph,counts)
    bad=list(root.glob('deploy/*/out/*/**/*.divergence.json'))
    if (root/'INTERFERENCE.json').exists():print('STOPPED: multi-process telemetry')
    if bad:print('TOKEN MISMATCH',len(bad),'first file',bad[0])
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
            from collections import Counter
            if any(v>1 for v in Counter(line.split(',')[0] for line in q.get('compute-apps',[]) if line.strip()).values()):
                S.write(root/'INTERFERENCE.json',q)
                return
            stop.wait(4)
def main():
    S.need(__debug__,'assertions required')
    op=sys.argv[1] if len(sys.argv)>1 else 'check'
    if op=='status':return status(Path(sys.argv[2]).resolve())
    import staging,report
    if op=='check':
        import selftest
        return selftest.main()
    S.need(op in ('prepare','run','qual','resume','score','inputs'),'unknown command')
    q=S.check();root=Path(os.environ['RUN']).resolve()
    for key in ('PREV_BENCH','BENCH_INPUTS','SPEED_DIR','SPEED_BANK'):
        if os.getenv(key) and op!='score':
            old=staging.env(key)
            S.need(not root.is_relative_to(old) and not old.is_relative_to(root),'keep inputs and output separate')
    if op=='score':
        S.need((root/'QUEUE_AUDITED.json').is_file(),'GPU audit incomplete')
    else:
        for p in (S.HERE,*[staging.env(k) for k in (() if op=='inputs' else ('PREVIOUS','CT_ORIGIN','PAPER9','PAPER4'))]):
            S.need(not root.is_relative_to(p),'do not write inside archives or the package')
        if op=='resume':S.need((root/'site.json').exists(),'no sealed run here')
        if op in ('run','qual'):S.need(not (root/'identity.json').exists(),'use resume for an existing run')
        if root.exists() and any(root.iterdir()):
            S.need((root/'.dl1536').exists(),'choose an empty private output directory')
        root.mkdir(exist_ok=True,parents=True,mode=0o700)
        S.write(root/'.dl1536',dict(plan=S.DIGEST))
    lock=(root/'.launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if op=='score':return S.run(root,score_only=True)
    if op=='inputs':
        (root/'private').mkdir(exist_ok=True)
        return staging.freeze_inputs(root)
    import selftest
    selftest.main()
    S.need(os.environ.get('CUDA_VISIBLE_DEVICES') is None or os.environ['CUDA_VISIBLE_DEVICES'] in ('0,1',','.join(S.devices())),'check GPU assignment; do not override restricted visibility')
    staging.stage(root)
    if op=='prepare':return
    def interrupt(*args):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    stop=threading.Event()
    sampler=threading.Thread(target=telemetry,args=(root,stop),daemon=True);sampler.start()
    try:
        S.run(root,qual_only=op=="qual")
    finally:
        stop.set();sampler.join(timeout=25)

if __name__=='__main__':main()
