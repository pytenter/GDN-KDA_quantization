from runner import ids,h,put,read,rows,dest
from pathlib import Path
import os,json,hashlib,time
from functools import lru_cache
job=os.environ.get('P33_JOB','qual')
align=job=='qual'
collect=job=='capture'
replay=job.startswith('replay_')
wave=job.startswith('wave_')
aa=job.startswith('aa_')
smoke=job=='smoke'
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(fs):
 return h(json.dumps([(str(x),digest(x)) for x in sorted(map(Path,fs))]).encode())
@lru_cache(None)
def sig(group):
 fs=[Path('results')/x for x in ['protocol.json','inputs.csv','models.json','assets.json','prior_anchors.json','anchors.json']]+list(Path('plans').glob('*'))+[Path(x) for x in ('frozen/short.json','private/weights.sha','frozen/mtp.sha','private/parent/manifest.json','src/single.sh')]+list(Path('src').glob('*.py'))
 if group in ('replay','natural'):fs+=[Path('frozen/bank.sha')]
 return fingerprint(fs)
def block():
 if replay:return job.split('_')[1]
 if wave:return read('plans/schedule.json')['passes'][int(job.split('_')[1])-1][0]
 return 'LC' if smoke else ''
def plan(group):
 if group=='capture':return [{'task_id':'capture-'+r['key'],'key':r['key']} for r in rows('results/inputs.csv') if r['group']=='speed32']
 if group=='aa':return [dict(r,task_id='aa-'+r['seq'],method=r['dispatch_method']) for r in rows('plans/KDA_P32e_schedule.csv')]
 return rows('plans/'+group+'.csv')
def root(group,name):return Path('raw')/group/name
def sealed(group,name,verify=False):
 path=root(group,name);f=path/'seal.json'
 if not f.exists():return False
 r=read(f);assert r['id']==name and r['signature']==sig(group),name
 if verify:
  for n,v in r['files'].items():assert digest(path/n)==v,name
 return True
def seal(group,name,doc,files=()):
 path=root(group,name);path.mkdir(exist_ok=True,parents=True)
 assert not sealed(group,name)
 # Atomic commit marker. Uncommitted artifacts live inside an attempt subdirectory.
 current=path/dest.name
 current.mkdir(exist_ok=True)
 put(current/'data.json',doc)
 for x in files:(current/x.name).hardlink_to(x)
 put(path/'seal.json',dict(id=name,signature=sig(group),attempt=dest.name,ts=time.time(),files={str(p.relative_to(path)):digest(p) for p in current.iterdir()}))
 print('SEALED',group,name,flush=True)
def at(group,name):
 d=root(group,name);return d/read(d/'seal.json')['attempt']
def load(group,name):return read(at(group,name)/'data.json')
