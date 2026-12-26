from plan01 import *
import traceback,shutil,fcntl,datetime
def now():return datetime.datetime.now().astimezone().isoformat()
def log(msg,**kw):
 v=dict(time=now(),phase=msg,**kw)
 with open(R/'ops/events.jsonl','ab') as f:f.write(blob(v)+b'\n')
 write(R/'ops/state.json',v);print(v,flush=True)
def verify():
 authority()
 assert os.environ['P01_UUID']==rd(R/'identity.json')['device']
 sig=rd(R/'protocol.json')
 for n,h in sig['code'].items():assert sha(R/n)==h,n
 for n in ['jobs','panel','qualification']:assert sha(R/(n+'.csv'))==sig[n]
 assert (R/'jobs.csv').read_bytes()==csvb([x for m in MODELS for x in rows(m) if not x['stage'].startswith('qual')])
 assert not list(R.glob('deploy/*/out/*/*.divergence.json'))
 for m in MODELS:
  assert sha(root(m)/'frozen.json')==sig['models'][m]['frozen']
  subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=root(m),check=True)
def watch():
 log('PRECHECK')
 cpu();verify()
 first=R/'ops/started.json'
 if not first.exists():write(first,dict(epoch=time.time(),date=now()))
 for m in MODELS:
  for tag in TAGS:
   verify()
   if tag=='timed':makeplans(m)
   if tag not in ['qualAR','qualSD']:
    assert (R/'checks'/f'{m}_qualified.json').is_file()
   p=path(m,tag);f=p/'complete.json'
   jobs=getplan(m,tag)
   assert jobs['device']==0
   assert len(jobs['jobs'])==len([q for q in rows(m) if q['stage']==tag])
   for trial in range(3):
    if f.exists():break
    assert shutil.disk_usage(R).free>4*1024**3
    old=list((p/'requests').glob('*.json'))
    if old:
     from audit01 import validate
     validate(m,tag,partial=True)
    verify()
    fn=R/'log'/f'{m}_{tag}_{time.time_ns()}.log'
    log('RUN',model=m,tag=tag,attempt=trial,receipts=len(old),log=fn.name)
    with open(fn,'xb')as out:
     rc=subprocess.call(['bash',str(R/'code/worker.sh'),m,tag],cwd=R,stdout=out,stderr=subprocess.STDOUT)
    if not rc:break
    log('EXIT',model=m,tag=tag,attempt=trial,rc=rc)
    if list(p.glob('*.divergence.json')):raise RuntimeError('mismatch, retained')
    tail=fn.read_bytes()[-18000:]
    if trial==2 or any(a in tail for a in (b'AssertionError',b'out of memory',b'not match',b'illegal memory',b'divergence')) or not any(a in tail for a in (b'Connection reset',b'Broken pipe',b'Timed out',b'BrokenPipeError')):raise RuntimeError(f'{m} {tag} failed')
    time.sleep(60*(trial+1))
   assert f.exists()
   log('CHECK',model=m,tag=tag)
   while not (R/'ops/audit.ready').is_file():time.sleep(5)
   assert sha(R/'code/audit01.py')==(R/'ops/audit.ready').read_text().strip()
   from audit01 import validate
   validate(m,tag)
   log('CHECKED',model=m,tag=tag,n=len(jobs['jobs']))
 verify(); log('REVIEW')
 while not (R/'ops/package.ready').is_file():time.sleep(10)
 subprocess.run(['sha256sum','--quiet','-c','ops/package.ready'],cwd=R,check=True)
 subprocess.run([sys.executable,'-B','code/package.py'],cwd=R,check=True)
 assert rd(R/'DONE.json')['verified']
 log('DONE')
if __name__=='__main__':
 try:watch()
 except BaseException as exc:
  traceback.print_exc();log('STOP',kind=type(exc).__name__);raise

