"""Detached output collector. No GPU work. Transfer only explicitly allowed signed files."""
from lib4 import *
import fcntl,gzip,re,tarfile
P=D/'public'
required=set('REPORT.md README.md protocol.json manifest.json jobs.csv trials.csv telemetry.csv verification.json T1.csv T2.csv T3.csv T3_bounds.csv T3_folds.csv T3_reached_second.csv T3_second_gate.csv T4.csv T5.csv T5_delta.csv T6.csv T7.csv T7_pairs.csv T7_prompts.csv T7_repeats.csv T8.csv anchors.csv early_stop.csv oof.csv bindings.csv fixed_times.csv external_coverage.csv cost_audit.csv cost_pairs.csv cost_wall.csv rounds.csv.gz decisions.csv requests.csv gdn_history.csv oracle_actions.csv oracle_gap.csv'.split())
def collect():
 lock=open('ops/package.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  alive=False
  with open('ops/driver.lock','a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:alive=True
  if not alive:break
  time.sleep(20)
 # Only retry interrupted CPU postprocessing when every GPU stage is already closed.
 for name,n in [('collectA',31),('collectB',128),('cost',31),('naturalA',576),('naturalB',288)]:
  assert read(D/name/'closed.json')['rc']==0 and len(paths(name))==n,name
 if not (P/'CHECKSUMS.sha256').exists():
  sp.run([sys.executable,'-B','report4.py'],check=True)
  sp.run([sys.executable,'-B','independent4.py','--write'],check=True)
 receipt=read(P/'verification.json')
 assert receipt['ok'] and receipt['requests']==864 and receipt['times']==11070 and receipt['controller_wall']==8856
 files={s.split('  ')[1]:s.split('  ')[0] for s in (P/'CHECKSUMS.sha256').read_text().splitlines()}
 assert set(files)==required,(required-set(files),set(files)-required)
 avoid=re.compile(rb'GPU-[0-9a-fA-F]{8}-|/root/|/home/|/Users/|@[^ /]+\.cc|PRIVATE KEY|(?:password|secret|access_token)\s*[=:]|"(?:ids|tokens|hidden_states|prob|text|raw_logits)"\s*:')
 for name,expected in files.items():
  path=P/name
  assert path.is_file() and not path.is_symlink() and sha(path)==expected
  if name.endswith('.gz'):
   with gzip.open(path,'rt') as fh:assert next(fh).strip()=='seq,turn,before,k,rows,L,N,raw_N,actions,reason'
  else:assert not avoid.search(path.read_bytes()),name
 out=D/'ops/results.tar.gz'
 tmp=out.with_suffix('.tmp')
 def anonymize(i):
  i.uid=i.gid=0;i.uname=i.gname='';i.mode=0o600
  return i
 with tarfile.open(tmp,'w:gz') as tar:
  for name in sorted(required|{'CHECKSUMS.sha256'}):tar.add(P/name,arcname=name,filter=anonymize)
 tmp.replace(out)
 put('ops/package.json',dict(sha256=sha(out),n=len(required)+1,bytes=out.stat().st_size,time=time.time()))
 print('sealed',read('ops/package.json'))
if __name__=='__main__':collect()
