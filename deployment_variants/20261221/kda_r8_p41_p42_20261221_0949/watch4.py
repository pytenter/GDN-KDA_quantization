"""Non-interfering read-only checks of the closed GPU jobs and active receipts."""
from lib4 import *
import fcntl,traceback
from independent4 import external,fixed,audit_freeze
lock=open('ops/verify-watch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
 try:
  for stage,fn in [('collectA',fixed),('collectB',external),('frozen',audit_freeze)]:
   f=Path(stage)/('ready.json' if stage=='frozen' else 'closed.json');r=Path('ops')/('checked_'+stage+'.json')
   if f.is_file() and (not r.exists() or read(r)['task']!=sha(f)):
    report=fn() if stage=='frozen' else fn()[1]
    put(r,dict(task=sha(f),time=time.time(),report=report))
    print(stage,report,flush=True)
  if Path('ops/checked_frozen.json').exists():break
 except Exception:
  traceback.print_exc();break
 time.sleep(8)
