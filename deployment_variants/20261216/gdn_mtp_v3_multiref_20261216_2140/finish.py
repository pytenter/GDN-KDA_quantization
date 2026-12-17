"""Deterministic local checkpointing. Never starts GPU inference."""
from common import *
import fcntl,shutil
import controls,allocation,other,recheck,report,panel_stats
def done(s,rep=0):
 return all((X/'out'/f'{s}-{d}-{rep}'/'SEALED').exists()for d in [0,1])
def finish():
 lock=open(X/'local'/'finish.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if os.getenv('ARCH_SSH') and (X/'local/use-remote').exists():
  from remote_finish import remote
  remote();return
 controls.ledger()
 import handoff
 handoff.summarize()
 if done('div'):other.divergences()
 if done('off'):controls.demo()
 if done('main'):
  main=panel_stats.load('main');panel_stats.summary(main,'P1');allocation.allocation(main)
  if done('swap',1):allocation.swap(main,panel_stats.load('swap'))
  if done('cost'):allocation.timing()
 if done('hi',1) and done('ar'):other.p3()
 if done('highref'):panel_stats.summary(panel_stats.load('highref'),'P3')
 if done('gp') and done('gpar'):other.p4()
 recheck.main();report.generate()
 shutil.copyfile(M/'REPRODUCE.md',Y/'REPRODUCE.md')
if __name__=='__main__':finish()
