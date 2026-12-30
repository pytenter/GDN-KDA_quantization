from pathlib import Path
import collections,json,os,sys,subprocess,time,fcntl
root=Path(os.environ['RUN'])
ops=Path(os.environ['ops'])
assert root.parent==Path(os.environ['RUNS'])
os.umask(0o077)
s=ops/(root.name+'.watch')
guard=s.with_suffix('.watchlock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def get(f):
    return json.loads(f.read_bytes()) if f.is_file() else {}
start=time.time()
while True:
    state=get(root/'START.json')
    pid=state.get('pid')
    alive=bool(pid and Path('/proc',str(pid)).is_dir() and b'run.py' in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0'))
    files={};passed={}
    for m in ['9B','4B']:
        for d in (root/'deploy'/m/'out').glob('*'):
            if d.is_dir():files[m+'_'+d.name]=sum(1 for _ in (d/'requests').glob('*.json'))
    for f in (root/'checks').glob('*.json'):passed[f.stem]=get(f)['n']
    sample=subprocess.run(['nvidia-smi','-i','0,1','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,timeout=12,text=True)
    data=dict(time=time.time(),gpu=sample.stdout.strip().splitlines(),alive=alive,files=files,passed=passed,done=(root/'DONE.json').is_file(),failed=[f.name for f in root.glob('*ERROR.json')]+[f.name for f in root.glob('FAILED.json')],gate=[get(root/('idle-check-%i.json'%i)).get('state') for i in [0,1]])
    with s.open('a') as f:f.write(json.dumps(data)+'\n')
    if not alive and (pid or time.time()-start>120):break
    time.sleep(75)
if data['done'] and get(root/'DONE.json').get('verified') is True:
    with (ops/(root.name+'.verify.log')).open('a') as v:
        t=get(root/'protocol.json')
        res=subprocess.run([t['python'],'-B','verify.py',str(root)],stdout=v,stderr=subprocess.STDOUT)
        if res.returncode==0:
            res=subprocess.run(['sha256sum',str(root/'DraftLatch_P0_Results.zip')],stdout=v,stderr=subprocess.STDOUT)
        (ops/(root.name+'.verify.rc')).write_text(str(res.returncode)+'\n')

