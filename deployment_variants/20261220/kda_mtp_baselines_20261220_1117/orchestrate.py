"""Restartable owner. CPU only; each child acquires the original card and per-slot locks."""
import sys,os,json,time,fcntl,subprocess,shutil,traceback,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
sys.path.insert(0,'src')
from runner import read,put,rows,h
from plan import valid,signature,MAP,config,file_sha
from calibrate import freeze,schedule,choose
O=Path('ops');lock=open(O/'pipeline.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
owner=str(time.time_ns());mu=threading.Lock()
cards=read('private/host.json')['gpu'];assert len(cards)==2 and len(set(cards))==2
def append(event,**kw):
 rec=dict(owner=owner,ts=time.time(),event=event,**kw)
 with mu:
  with open(O/'ledger.jsonl','a') as f:
   f.write(json.dumps(rec)+'\n');f.flush();os.fsync(f.fileno())
  print(json.dumps(rec),flush=True)
def progress(stage,g,proc,tag):
 folder=Path('raw')/stage
 n=sum(1 for p in folder.glob('*.sha'))
 current=O/tag/'engine.log'
 put(O/f'heartbeat{g}.json',dict(epoch=owner,pid=os.getpid(),child=proc.pid,tag=tag,stage=stage,ts=time.time(),n=n,last_activity=current.stat().st_mtime if current.exists() else None,available=shutil.disk_usage('.').free))
def run(g,kind,stage,*args):
 tag=f'{stage}-{kind}-g{g}-{time.time_ns()}'
 log=O/(tag+'.outer')
 cmd=['bash','one.sh',str(g),tag,kind,stage,*map(str,args)]
 with log.open('x') as f:
  proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
  append('start',g=g,pid=proc.pid,cmd=cmd)
  while True:
   progress(stage,g,proc,tag)
   try:code=proc.wait(timeout=60);break
   except subprocess.TimeoutExpired:continue
 (O/(tag+'.rc')).write_text(str(code)+'\n')
 p=O/tag
 append('exit',g=g,tag=tag,rc=code)
 if code or not (p/'pass.json').is_file() or not read(p/'pass.json')['ok'] or int((p/'exit.rc').read_text()):
  tail=(p/'engine.log').read_text(errors='ignore')[-5000:] if (p/'engine.log').exists() else log.read_text()[-2000:]
  append('failure',g=g,tag=tag)
  if any(z in tail for z in ('ConnectionResetError','Interrupted system call','Resource temporarily unavailable','BrokenPipeError')) and 'AssertionError' not in tail:
   return None
  raise RuntimeError(tag)
 m=read(p/'manifest.json')
 assert cards[g].removeprefix('GPU-')==m['uuid'].removeprefix('GPU-') and m['block']==kind and m['mode']==stage
 assert m['gpu']=='NVIDIA GeForce RTX 4090' and m['numeric']=='aligned'
 if kind=='B':
  graphs=read(p/'graphs.json')
  assert len(graphs['states'])==15 and len(graphs['grouped'])==90 and graphs['splits']==16
  assert read(p/'state.json')['cache_len']==32 and m['splits']==16
 return tag
def launch(g,b,s,*args):
 for i in range(2):
  tag=run(g,b,s,*args)
  if tag:return tag
  time.sleep(30)
 raise RuntimeError((g,b,s,args))
def both(fn):
 with ThreadPoolExecutor(max_workers=2) as ex:return list(ex.map(fn,[0,1]))
def fit():
 freeze()
 if not Path('results/fit.json').is_file():
  assert len(list(Path('raw/train').glob('*.json')))==128
  with (O/('fit-'+owner+'.log')).open('x') as f:subprocess.run(['bash','fit.sh'],stdout=f,stderr=subprocess.STDOUT,check=True)
 info=read('results/fit.json')
 assert info['train_prompts']==96 and len(info['training'])==128
 for name,sha in info['sha'].items():assert file_sha('frozen/'+name)==sha
 append('fit',width=info['width'],positions=info['positions'],prior_equal=info['prior_equal'])
def calibration():
 fit();stage='calibration';stamp=signature(stage)
 ready=Path('frozen/cal_ready.json')
 if not ready.exists():
  tags=both(lambda g:launch(g,'B','precheck'))
  put(ready,dict(signature=stamp,passed=tags))
 assert read(ready)['signature']==stamp
 def unit(g):
  if all(valid(j,stamp,stage) for j in schedule() if j['gpu']==g):return 'verified'
  return launch(g,'B',stage)
 both(unit)
 choose()
 append('selected',parameters=read('frozen/selected.json')['selection'])
def gate():
 stage='formal';p=Path('frozen/protocol.json');stamp=signature(stage)
 assert read('frozen/selected.json')['training_signature']==signature('calibration')
 if not p.exists():
  def verify(g):return [launch(g,'A1','gate'),launch(g,'B','gate')]
  check=both(verify)
  prot=dict(run_id=Path.cwd().name,reference='5568401d3f48999aed9abccf35287e763782b391',method_map=MAP,
     expectation=1792,n_per_band=896,n_prompts=128,rep=2,train=128,extra_validation=32,
     scope='SPEED-Bench v1.1 exposed development, no held-out prompts',
     device='two independent RTX 4090 TP1 batch1, paired on same UUID',state='FP32 KDA, spec ReplaySSM ring=32',
     engine='SGLang 0.5.19 project build, BF16 weights+KV, aligned target, no prefix caching',graph=True,verify_split=16,extend_split=16,
     nextn='Ling layer 24, greedy top1, cap 15, k+1 verify',preset={'C':2},seed=1,temperature=0,top_k=1,top_p=1.,cap=4096,eos=156895,
     decode='sum(n-first_n) / sum(end-first_packet)',e2e='sum(n)/sum(end-start)',
     stratified_bootstrap=[446,10000,0.025,0.975,0.003125,0.996875],
     gate=check,sha={str(x):file_sha(x) for x in [*sorted(Path('src').glob('*.py')),Path('src/single.sh'),Path('one.sh'),Path('results/inputs.csv'),Path('results/panel.csv'),Path('results/models.json'),Path('frozen/selected.json')]},
     signature=stamp,thresholds=read('frozen/selected.json')['selection'])
  assert signature(stage)==stamp
  put(p,prot)
 assert read(p)['signature']==stamp
 append('qualified',signature=stamp)
def formal():
 stage='formal';stamp=signature(stage);assert read('frozen/protocol.json')['signature']==stamp
 panel=rows('results/panel.csv')
 assert len(set(j['id'] for j in panel))==len(panel)==1792
 def unit(g):
  jobs=[j for j in panel if int(j['gpu'])==g]
  assert [int(j['seq']) for j in jobs]==list(range(1,897))
  for ar,group in groupby(jobs,key=lambda j:j['method']=='A'):
   group=list(group)
   if all(valid(j,stamp,stage) for j in group):continue
   if shutil.disk_usage('.').free<1200*1024**2:raise RuntimeError('storage reserve reached')
   launch(g,'A1' if ar else 'B',stage,group[0]['seq'],group[-1]['seq'])
   assert all(valid(j,stamp,stage) for j in group)
   append('sealed',g=g,through=group[-1]['seq'])
  put(O/('verified%d.json'%g),dict(signature=stamp,count=len(jobs)))
 both(unit)
 assert len(list(Path('raw/formal').glob('*.sha')))==1792
 append('complete',count=1792)
append('owner',pid=os.getpid(),args=sys.argv[1:])
try:
 mode=sys.argv[1]
 assert mode in ('fit','calibration','gate','formal','all')
 if mode=='fit':fit()
 if mode in ('calibration','all'):calibration()
 if mode in ('gate','all'):gate()
 if mode in ('formal','all'):formal()
 append('pass',target=mode)
except BaseException as e:
 append('error',reason=str(e));raise
