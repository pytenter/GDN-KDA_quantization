"""Recover the short phase via a standalone audit copy. No engine or model changes."""
from pathlib import Path
from collections import Counter
import os,sys,csv,json,hashlib,subprocess,fcntl,shutil,difflib
root=Path(os.environ['RUN']);wk=Path(os.environ['WK']);d=root/(root.name+'_short'); original=d/'code/adapter.py'
sys.path.insert(0,str(wk/'TAU_Sensitivity'))
from plan import put,digest,rd,csvread,verify
from score import audit_phase
from bridge import check_site,render
verify()
locks=[]
for path in (root/'master.lock',Path.home()/'.tau40-ab4-two4090.lock',d/'ops/worker0.lock',d/'ops/worker1.lock'):
 f=path.open('a');fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX);locks.append(f)
assert not (root/'DONE.json').exists()
assert not (d/'COMPLETED.json').exists()
assert rd(root/'status.json')['state']=='INCOMPLETE'
devices=check_site(Path(os.environ['PREVIOUS']),Path(os.environ['CT_ORIGIN']))
assert devices==rd(root/'identity.json')['devices']
assert digest(original)=='414361b5bcf8f22373b7a6c433d6da7da39c0135e5f246e105462bdd9684326f'
assert all((d/k).read_bytes()==b for k,b in render('short').items())
assert not list((d/'deploy').glob('*/out/*/*.divergence.json'))
jobs=csvread(d/'jobs.csv')
assert jobs==[v for v in csvread(wk/'TAU_Sensitivity/jobs.csv') if v['scope']=='short']
data=csvread(d/'gpu0.csv')+csvread(d/'gpu1.csv')
for x in [jobs,data]:
 assert len(x)==640 and len(set(r['job_id'] for r in x))==640
 assert sum(r['arm']=='AR'for r in x)==64
 assert all(r['dataset']=='MT' for r in x if r['turn']=='2')
 t2=Counter((r['model'],r['gpu'],r['arm']) for r in x if r['turn']=='2')
 assert len(t2)==40 and set(t2.values())=={4} and sum(t2.values())==160
assert all(all(r[k]==v for k,v in j.items())for r,j in zip(data,jobs,strict=True))
assert len(set(x['raw_sha'] for x in data))==640 and all(x['ids_equal']=='1' for x in data)
backup=wk/'recovery';backup.mkdir(exist_ok=True)
for p in [root/'status.json', d/'ops/raw_audit.log',root.with_suffix('.driver.log')]:
 if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
if not (backup/'failed_public').exists():shutil.copytree(d/'public',backup/'failed_public')
old=original.read_text();needle="counter['second_turn']==80"
assert old.count(needle)==1
new=old.replace(needle,"counter['second_turn']==sum(j['turn']=='2' for j in jobs)==160")
audit=backup/'audit_short_160.py'
put(audit,new.encode())
delta=''.join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),'a/runtime/short/adapter.py','b/runtime/short/adapter.py'))
put(backup/'audit.patch',delta.encode())
print('short receipt gate validated',len(data),'second turn',sum(t2.values()),'new audit sha',digest(audit),flush=True)
sys.path.insert(0,str(d/'code'))
os.chdir(d)
env={'__name__':'standalone_audit_160','__file__':str(audit)}
exec(compile(audit.read_bytes(),str(audit),'exec'),env)
env['audit']()
a=rd(d/'audit_raw.json')
assert (a['counts']['second_turn'],a['counts']['A1'])==(160,64)
assert audit_phase(d,'short')==data
put(backup/'audit-verification.json',dict(old=digest(original),corrected=digest(audit),jobs_sha=digest(d/'jobs.csv'),inputs=640,turn2=160,A1=64,engine_changed=False,clocks_changed=False,verification=rd(d/'recheck.json')))
put(d/'COMPLETED.json',dict(audit=digest(d/'audit_raw.json'),scope='short',requests=640))
print('Short verified',rd(d/'recheck.json'),flush=True)
