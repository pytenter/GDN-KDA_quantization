"""Wait on existing jobs, never interrupt or change another process."""
import fcntl,os,time,subprocess,json,sys
from pathlib import Path
def data(query):return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader'],text=True).strip().splitlines()
nx=Path(sys.argv[1])
cards=set(json.loads((nx/'manifest.json').read_bytes())['cards'].values())
assert len(cards)==2 and cards.issubset(data('--query-gpu=uuid'))
end=time.monotonic()+60*int(os.environ.get('WAIT_MIN','360'))
while True:
 busy=set(data('--query-compute-apps=gpu_uuid'))&cards
 pending=False
 if not (nx/'ops/gpu_done.json').exists() and (nx/'ops/driver.lock').exists():
  with open(nx/'ops/driver.lock','r') as h:
   try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:pending=True
 if not pending and not busy:break
 if time.monotonic()>end:raise SystemExit('Original GPU stages incomplete or device busy. Safe to resume.')
 print('Waiting for previous GPU stages or running GPU processes',flush=True);time.sleep(45)
