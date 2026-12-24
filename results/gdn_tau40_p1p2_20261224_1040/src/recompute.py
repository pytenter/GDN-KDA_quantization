"""Recompute the release from anonymized stream and per-round counters, no GPU."""
from pathlib import Path
import os,tempfile,hashlib,csv,json,sys,shutil,math
from collections import Counter
from recheck import recheck
from plan import MODELS,TASKS,ROLES,TAU,PHYSICAL,make_choice,schedule,csvbytes,sha,normalized
from score import statistics
def read(p):return json.loads(p.read_bytes())
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def compare(a,b):
 assert len(a)==len(b)
 for x,y in zip(a,b):
  assert set(x)==set(y)
  for k in x:
   if str(x[k])!=str(y[k]):
    assert math.isclose(float(x[k]),float(y[k]),rel_tol=1e-10,abs_tol=1e-8),(k,x[k],y[k])
def main(r):
 if not __debug__:raise RuntimeError("Do not disable assertions")
 if (r/'CHECKSUMS.sha256').exists():
  for line in (r/'CHECKSUMS.sha256').read_text().splitlines():
   h,p=line.split('  ',1);assert (r/p).resolve().is_relative_to(r) and sha((r/p).read_bytes())==h,p
 locked=read(r/'fixed.lock.json')
 subjects=set();digests=set()
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);shutil.copyfile(r/'fixed.lock.json',root/'fixed.lock.json')
  for phase in ('P1','P2'):
   src=r/phase;d=root/phase;d.mkdir()
   for f in ('jobs.csv','gpu0.csv','gpu1.csv','selection.csv','public','stats'):
    (d/f).symlink_to(src/f,target_is_directory=(src/f).is_dir())
   q=read(src/'queue.json')
   assert q['phase']==phase and q['physical']==PHYSICAL[phase]
   if phase=='P2':
    assert q['fixed_depth']==locked['k'] and q['lock_sha256']==sha((r/'fixed.lock.json').read_bytes())
   else:
    for f,h in locked['files'].items():
     if f!='protocol.json':assert sha((src/f).read_bytes())==h
   assert q['design_sha256']==sha((r/'design.json').read_bytes())
   cases=rows(d/'selection.csv');meta={x['unit']:x for x in cases}
   assert subjects.isdisjoint(meta);subjects.update(meta)
   assert csvbytes(schedule(cases,phase,q['fixed_depth']))==(d/'jobs.csv').read_bytes()
   raw=rows(d/'gpu0.csv')+rows(d/'gpu1.csv')
   audit=read(src/'audit_raw.json')
   assert len(raw)==audit['physical']==q['physical']
   for f,hh in audit['sha256'].items():assert sha((src/f).read_bytes())==hh
   idx={}
   for x in raw:
    assert x['raw_sha'] not in digests
    digests.add(x['raw_sha'])
    assert x['protocol']==audit['protocol'] and x['ids_equal']==x['fresh']=='1'
    m,u,t,a=x['model'],x['unit'],int(x['turn']),x['method']
    arm='BestFixed' if phase=='P2' and a.startswith('fixed') else a
    idx[m,u,t,arm]=x
    ar=idx[m,u,t,'ar']
    assert all(x[z]==ar[z] for z in ('gpu','input_sha256','output_sha256','output_tokens','history_sha256','stop'))
    if t==2:assert x['history_sha256']==idx[m,u,1,'ar']['output_sha256']
    if a.startswith('fixed'):
     assert int(x['decisions'])==0 and int(x['depth_hist'].split()[int(a[5:])-1])==int(x['rounds'])
   assert len(idx)==len(raw)
   if phase=='P1':
    choice,rank=make_choice(idx)
    assert choice==locked['k']; compare(rank,rows(d/'stats/depth.csv'))
   recheck(d,phase)
   check=read(d/'independent.json')
   old=read(src/'independent.json')
   for k,v in old.items():
    if k not in ('max_absolute_error','run_id'):assert check[k]==v
   for calc,file in zip(statistics(q,idx,meta),('rates','effects','average')):
    if calc:compare(calc,rows(d/'stats'/(file+'.csv')))
  assert len(digests)==9408 and len(subjects)==400
 print('PASS: 9408 distinct receipts, 400 units, six k and both clocks. Server-only: private token and runtime identity checks.')
if __name__=='__main__':main(Path(__file__).resolve().parents[1])
