"""Sequential band gates; launch each GPU lane once, seal output hashes, stop on a failed lane."""
import subprocess,fcntl,traceback
from study import *
os.chdir(W)
guard=open('queue.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
protocol=controlhash()
def event(what,**kw):
 v=dict(event=what,utc=time.time(),**kw)
 with open(W/'journal.jsonl','a')as f:f.write(json.dumps(v)+'\n')
 write(W/'state.json',v);print(v,flush=True)
def check():
 subprocess.run(['sha256sum','--quiet','-c','controller-v2.sha256'],check=True)
 for row in (W/'frozen.sha256').read_text().splitlines():
  h,f=row.split();assert sha(W/f)==h,f
 assert controlhash()==protocol and shutil.disk_usage(W).free>2*1024**3
def seal(job,task):
 sealpath=job/'SEALED'
 if sealpath.exists():
  for s in sealpath.read_text().splitlines():
   h,f=s.split(None,1);assert sha(job/f)==h
  assert read(job/'checked.json')['protocol']==protocol
  return read(job/'checked.json')
 rec=audit(job,task,protocol)
 write(job/'checked.json',rec)
 paths=sorted(f for f in job.rglob('*') if f.is_file() and f.name not in ['controller.json','SEALED.tmp','SEALED'])
 tmp=job/'SEALED.tmp';tmp.write_text(''.join(sha(f)+'  '+str(f.relative_to(job))+'\n'for f in paths));tmp.replace(sealpath)
 return rec
def verify_partial(path,task):
 if not path.exists():return
 if (path/'manifest.json').exists():
  v=read(path/'manifest.json')
  assert v['protocol']==protocol and v['schedule']==path.name
 for f in (path/'requests').glob('*.json'):receipt(f,protocol)
 for f in (path/'cross').glob('*.json'):block(read(f),task['phase'],protocol)
def run(g,phase,r=0):
 check();s=tasks(['speed32','speed8']);active=[];stage=[]
 if phase=='hi':
  picks=select(g)
  if (W/'choices'/g).exists():assert read(W/'choices'/g)==picks
  else:write(W/'choices'/g,picks)
 if phase=='div':
  meta=divergence(g);write(W/'old.json',meta)
 for d in [0,1]:
  nm=name(g,phase,d,r);t=s[nm]
  if phase=='hi':t['actual']={k:picks[k] for k in t['keys']}
  if phase=='div':t['keys']=[k for k in t['keys'] if k+':'+A in meta]
  if not t['keys']:continue
  stage.append(nm)
 if not stage:event('empty',band=g,phase=phase);return
 current=read(W/'tasks.json')
 for nm in stage:
  if (W/'out'/nm/'manifest.json').exists():assert current[nm]==s[nm]
  current[nm]=s[nm]
 write(W/'tasks.json',current);event('stage',jobs=stage,protocol=protocol)
 for nm in stage:
  t=s[nm];d=t['device'];job=W/'out'/nm;rc=W/(nm+'.rc')
  if (job/'SEALED').exists():continue
  if rc.exists():
   assert rc.read_text().strip()=='0',(nm,'previous failure')
   continue
  verify_partial(job,t)
  for _ in range(30):
   used=int(subprocess.check_output(['nvidia-smi','-i',str(d),'--query-gpu=memory.used','--format=csv,noheader,nounits']))
   if used<256:break
   time.sleep(3)
  assert used<256,(nm,'not idle')
  log=open(W/(nm+'.log'),'ab');process=subprocess.Popen(['bash','run-v2.sh',nm,str(d),phase,str(r),protocol],stdout=log,stderr=subprocess.STDOUT)
  active.append((nm,process,log));event('launch',name=nm,pid=process.pid)
 while active:
  for e in list(active):
   nm,p,log=e
   if p.poll() is not None:
    status=p.wait();log.close();(W/(nm+'.rc')).write_text(str(status)+'\n')
    event('exit',name=nm,rc=status);active.remove(e)
  if active:time.sleep(8)
 for nm in stage:
  assert (W/(nm+'.rc')).read_text().strip()=='0',nm
  event('verified',name=nm,**seal(W/'out'/nm,s[nm]))
def main():
 for g in ['speed32','speed8']:
  run(g,'qualify');run(g,'smoke');run(g,'highref')
  for rep in [0,1]:run(g,'hi',rep)
  run(g,'cost');run(g,'div')
  event('band_complete',band=g)
 event('queue_complete')
if __name__=='__main__':
 try:main()
 except Exception as e:
  event('failure',error=repr(e)[:350]);traceback.print_exc();raise
