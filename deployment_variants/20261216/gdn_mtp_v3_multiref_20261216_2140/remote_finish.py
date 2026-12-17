"""Run all memory-heavy bootstraps on the private CPU archive after verifying receipts."""
from common import *
import shlex,subprocess
def remote():
 opts=shlex.split(os.environ['ARCH_SSH']);dest=os.environ['ARCH_DIR']
 path=shlex.quote(dest);src='run/'+X.name;folder='results/'+X.name
 for f in (X/'out').glob('*/SEALED'):
  h=(X/'backup'/(f.parent.name+'.ok'))
  if not h.exists():raise RuntimeError('pending backup: '+f.parent.name)
 cmd='set -eu; umask 077; cd '+path+'; cat >'+src+'/events.part; mv '+src+'/events.part '+src+'/events.jsonl; bash cpu.sh'
 with open(X/'events.jsonl','rb') as f:
  subprocess.run(['ssh','-o','BatchMode=yes']+opts+[cmd],stdin=f,check=True)
 target=X/'local'/'calculated';target.mkdir(exist_ok=True)
 subprocess.run(['rsync','-az','--partial','-e',shlex.join(['ssh','-o','BatchMode=yes']+opts[:-1]),opts[-1]+':'+dest+'/'+folder+'/',str(target)+'/'],check=True)
 for row in (target/'cpu_sums.txt').read_text().splitlines():
  h,n=row.split(None,1);p=target/n;assert p.resolve().parent==target.resolve() and sha(p.read_bytes())==h,n
  t=Y/(p.name+'.tmp');t.write_bytes(p.read_bytes());t.replace(Y/p.name)
 print('CPU archive mirrored',read(Y/'recheck.json'))
