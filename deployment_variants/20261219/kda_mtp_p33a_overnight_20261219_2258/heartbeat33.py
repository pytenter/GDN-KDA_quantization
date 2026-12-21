from pathlib import Path
import json,sys,time,os,fcntl
from runner import put,read
# The preliminary capture is already running. Adopt only a successful, released run.
import supervise as s
def main():
 f=open('ops/chain.lock','a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=read('ops/capture01.start');t=time.time()
 while s.tick(start['pid'])==start['proc_start'] or time.time()-t<6:
  if Path('ops/capture01.end').exists():break
  time.sleep(10)
 with open('ops/supervise.lock','a') as g:
  fcntl.flock(g,fcntl.LOCK_EX)
  if not Path('ops/ok/capture').exists():s.incident('capture','capture01','preliminary capture incomplete, rechecking sealed tasks')
  else:
   from gate33 import gate
   gate('capture','capture01')
 os.execv(sys.executable,[sys.executable,'-uB','supervise.py'])
if __name__=='__main__':main()
