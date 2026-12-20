"""Check the development grid, ranking and matched training runs."""
import csv,hashlib,statistics,sys,json,math,argparse,itertools,random
from pathlib import Path
from collections import defaultdict,Counter

def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
  for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def same(a,b):
 assert math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-10),(a,b)
def verify_train(root):
 v=read(root/'training_all.json');allrows=rows(root/'progress.csv')
 assert len(v)==34 and len(allrows)==35
 assert len(set((a['tag'],a['seed']) for a in v))==34
 assert all(a['updates']==256 and a['targets']==sum(a['labels_by_depth'])==32504 for a in v)
 assert len(set(a['dev_hash'] for a in v))==1
 for a in v:
  same(sum(a['mean_weight_by_depth']),1)
  r,=[r for r in allrows if r['tag']==a['tag'] and int(r['seed'])==a['seed']]
  assert r['sha']==a['sha']
  for k in ('L5','L8','L15','P1','P2','P3','P4','P5'):same(a[k],r[k])
 def key(a):return tuple(-float(a[n]) for n in ('L5','L8','P3','L15'))+(int(a['k']),a['tag'])
 base=[r for r in v if r['seed']==446]
 grid=sorted([r for r in base if r['lr']==1e-5],key=key)
 assert len(base)==28 and len(grid)==24
 assert {(r['k'],r['beta']) for r in grid}==set(itertools.product([2,3,4,5,6,8],[.4,.6,.8,1.]))
 assert [t['tag'] for t in grid]==[t['tag'] for t in rows(root/'grid.csv')]
 assert [t['tag'] for t in sorted(base,key=key)]==[t['tag'] for t in rows(root/'all446.csv')]
 first=grid[0];second=next(t for t in grid if t['k']!=first['k'])
 assert {(t['k'],t['beta'],t['lr']) for t in base if t['lr']!=1e-5}=={(t['k'],t['beta'],lr) for t in [first,second] for lr in [5e-6,2e-5]}
 ref="R4_b06_lr1e-05";pool=[ref]+[t["tag"] for t in sorted(base,key=key) if t["tag"]!=ref][:2]
 board=rows(root/'three_seeds.csv')
 assert len(board)==3 and {r['tag'] for r in board}==set(pool)
 for a in board:
  triple=[r for r in v if r['tag']==a['tag']]
  assert {r['seed'] for r in triple}=={446,447,448}
  for k in ('L5','L8','L15','P1','P2','P3','P4','P5'):
   same(statistics.mean(r[k] for r in triple),a[k])
   same(statistics.stdev(r[k] for r in triple),a['sd_'+k])
 m=read(root/'to_native.json')['models']
 assert [t['tag'] for t in m]==['old_R4']+[x['tag'] for x in sorted(board,key=key)[:2]]
 assert all(t['seed']==446 and any(x['sha']==t['sha'] and x['tag']==t['tag'] and x['seed']=='446' for x in allrows) for t in m)
 return m
if __name__=='__main__':
 print('Verified 34 runs. Selected:', [x['tag'] for x in verify_train(Path(sys.argv[1]))])
