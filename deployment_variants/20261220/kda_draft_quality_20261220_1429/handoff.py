"""Freeze the known queue owner only. Child engines finish naturally. Never signal a GPU worker."""
import os,json,sys,signal,time
from pathlib import Path
p=Path('private/paused.json')
y=Path(os.environ['SOURCE_RUN'])
def inspect(pid):
 q=Path('/proc')/str(pid)
 assert (q/'cwd').resolve()==y.resolve()
 argv=(q/'cmdline').read_bytes().decode().strip('\0').split('\0')
 assert argv[1:]==['-uB','orchestrate.py','all']
 return dict(pid=pid,argv=argv,tick=int((q/'stat').read_text().split()[21]),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
if sys.argv[1]=='pause':
 log=list(map(json.loads,(y/'ops/ledger.jsonl').read_text().splitlines()))
 row=next(r for r in reversed(log) if r['event']=='owner')
 pid=row['pid'];who=inspect(pid)
 assert row['owner']==log[-1]['owner'] and log[-1]['event']=='start' and log[-1]['cmd'][5]=='formal'
 assert (Path('/proc')/str(log[-1]['pid'])/'stat').read_text().split()[3]==str(pid)
 with p.open('x') as f:json.dump(who,f)
 assert inspect(pid)==who
 os.kill(pid,signal.SIGSTOP);time.sleep(.3)
 assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T'
 print('queue dispatch suspended; active children left running',pid)
elif sys.argv[1]=='resume':
 who=json.load(p.open());pid=who['pid']
 assert inspect(pid)==who and Path(f'/proc/{pid}/stat').read_text().split()[2]=='T'
 os.kill(pid,signal.SIGCONT)
 Path('private/continued').write_text(str(time.time()))
 print('resumed',pid)
