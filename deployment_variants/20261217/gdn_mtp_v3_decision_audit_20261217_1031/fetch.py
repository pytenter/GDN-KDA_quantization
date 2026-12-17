"""Copy sealed jobs, skip large controller copies, verify each source digest in a temporary folder."""
from common import *
import shlex,subprocess,fcntl
lock=open(W/'local/fetch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ssh=shlex.split(os.environ['SS']);remote=os.environ['GDN_REMOTE_RUN']
assert remote.endswith('/'+W.name) and remote.startswith('/') and __import__('re').fullmatch(r'[/a-zA-Z0-9_.-]+',remote) and '..' not in Path(remote).parts
def cmd(s):return subprocess.check_output(ssh+['cd '+remote+' && '+s])
assert cmd('sha256sum frozen.sha256').decode().split()[0]==sha(W/'frozen.sha256')
jobs=cmd('find out -maxdepth 2 -name SEALED').decode().splitlines()
for name in sorted(jobs):
 job=Path(name).parent.name
 assert job.startswith(('speed8-','speed32-')) and job.replace('-','').isalnum()
 f=W/'out'/job
 if f.exists():
  assert sha(f/'SEALED')==cmd('sha256sum '+name).decode().split()[0]
  continue
 tmp=W/'local'/job;tmp.mkdir(parents=True,exist_ok=True)
 arg=' '.join(map(shlex.quote,ssh[:-1]))
 subprocess.run(['rsync','-az','--partial','--exclude=controller.json','-e',arg,ssh[-1]+':'+remote+'/out/'+job+'/',str(tmp)+'/'],check=True)
 for s in (tmp/'SEALED').read_text().splitlines():
  h,p=s.split(None,1);assert sha(tmp/p)==h
 f.parent.mkdir(exist_ok=True)
 tmp.rename(f);print(job,read(f/'checked.json')['requests'],'verified',flush=True)
subprocess.run(['rsync','-az','-e',' '.join(map(shlex.quote,ssh[:-1])),ssh[-1]+':'+remote+'/results/',str(R)+'/'],check=True)
for name in ['tasks.json','old.json','journal.jsonl','state.json']:
 if cmd('test -f '+name+' && echo y || true').strip():
  tmp=W/'local'/(name+'.tmp');tmp.write_bytes(cmd('cat '+name));tmp.replace(W/name)
print(len(jobs),'sealed',read(W/'state.json') if (W/'state.json').exists() else 'qualifying')
