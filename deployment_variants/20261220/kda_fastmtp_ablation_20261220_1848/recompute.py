"""Recompute ranking independently using the blinded per-request records only.
Run locally with: python recompute.py RESULTS_DIR --reference fixed/natural.csv"""
import csv,hashlib,statistics,sys,json,math,argparse,itertools,random
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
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
def verify_quality(root,arms):
 q=rows(root/'native_scores.csv')
 assert len(q)==738 and len({(x['key'],x['anchor'],x['prefix_sha']) for x in q})==246
 assert len(set((r['key'],r['anchor'],r['arm']) for r in q))==738
 for x in rows(root/'quality.csv'):
  v=[int(r['L15']) for r in q if r['arm']==x['tag'] and ('speed32-' in r['key'])==(x['band']=='32K')]
  assert len(v)==int(x['n'])==(127 if x['band']=='8K' else 119)
  for k in (5,8,15):same(sum(min(k,z) for z in v)/len(v),x['L'+str(k)])
  for k in range(1,16):same(sum(z>=k for z in v)/len(v),x['P'+str(k)])
def main(root,reference):
 mods=verify_train(root);arms=[m['tag'] for m in mods]
 verify_quality(root,arms)
 decision=read(root/'decision.json')
 assert hashfile(root/'natural.csv')==decision['measurement_sha']
 assert hashfile(root/'to_native.json')==decision['models_sha']
 questions={}
 for r in rows(reference):
  if r['arm']=='A1':questions[r['key']]=r
 assert len(questions)==32 and min(int(v['n']) for v in questions.values())==17
 ms=rows(root/'natural.csv')
 assert len(ms)==1440 and len(set(r['gpu'] for r in ms))==1 and len(set((r['tag'],r['key'],r['k'],r['repeat']) for r in ms))==1440
 assert {r['gpu'] for r in ms}=={read(root/'manifest.json')['gpu']}
 times=defaultdict(lambda:[0,0]);byarm={m['tag']:m['sha'] for m in mods}
 for r in ms:
  q=questions[r['key']]
  assert all(r[n]==q[n] for n in ('input_sha','output_sha','end','n'))
  assert r['sha']==byarm[r['tag']] and int(r['repeat']) in (1,2,3) and 1<=int(r['k'])<=5
  assert int(r['decode_n'])+1==int(r['n']) and 0<int(r['decode_ns'])<int(r['total_ns'])
  pair=times[r['tag'],r['key'],int(r['k'])]
  pair[0]+=int(r['decode_ns']);pair[1]+=int(r['total_ns'])
 assert len(times)==480
 rnd=np.random.default_rng(446)
 ratios=[]
 for band in ('8K','32K'):
  qs=[q for q in questions.values() if q['cell'].startswith(band+'-')]
  n=len(qs);assert n==16
  nout=np.array([int(q['n']) for q in qs])
  units=np.ones((10001,n),dtype=np.int64)
  for c,f in sorted(set((q['cell'],int(q['fold'])) for q in qs)):
   idx=[j for j,q in enumerate(qs) if (q['cell'],int(q['fold']))==(c,f)]
   assert len(idx)==2
   units[1:,idx]=rnd.multinomial(2,[.5,.5],size=10000)
  costs=[]
  for tag in arms:
   ns=np.array([[times[tag,q['key'],k] for k in range(1,6)] for q in qs],dtype=np.int64)
   for k,(d,t) in enumerate(ns.sum(axis=0),1):
    a,=[r for r in rows(root/'fixed.csv') if r['tag']==tag and r['band']==band and int(r['k'])==k]
    same(a['decode_tps'],3e9*(nout-1).sum()/d);same(a['e2e_tps'],3e9*nout.sum()/t)
   out=np.zeros((len(units),2),dtype=np.int64)
   picks=[]
   for f in range(4):
    held=[j for j,q in enumerate(qs) if int(q['fold'])==f]
    train=np.copy(units);train[:,held]=0
    k=np.argmin(train@ns[:,:,0],axis=1)
    picks.append(1+int(k[0]))
    for j in held:out+=units[:,j,None]*ns[j,k,:]
   a,=[r for r in rows(root/'crossfit.csv') if r['tag']==tag and r['band']==band]
   same(a['decode_tps'],3e9*(nout-1).sum()/out[0,0]);same(a['e2e_tps'],3e9*nout.sum()/out[0,1])
   assert picks==list(map(int,a['k_by_heldout_fold'].split()))
   costs.append(out)
  ratios.append(np.array(costs[0])[None]/np.array(costs))
 joint=(np.sqrt(ratios[0]*ratios[1])-1)*100
 ranked=rows(root/'ranking.csv')
 for t,line in enumerate(arms):
  r,=[x for x in ranked if x['tag']==line]
  same(r['joint_pct'],joint[t,0,0]);same(r['e2e_joint_pct'],joint[t,0,1])
  for i,b in enumerate(['8K','32K']):same(r['gain_'+b+'_pct'],100*(ratios[i][t,0,0]-1))
  for val,name in zip(np.percentile(joint[t,1:,0],[1.25,98.75]),['lo97_5_pct','hi97_5_pct']):same(r[name],val)
 ranked=sorted(ranked,key=lambda r:-float(r['joint_pct']))
 assert ranked[0]['tag']==decision['point_leader']['tag']
 assert next((x['tag'] for x in ranked if float(x['lo97_5_pct'])>0),'old_R4')==decision['recommendation']['tag']
 assert decision['bootstrap']==10000 and decision['complete_grid']
 print("PASS 34 trained, 738 matched anchor rows, 1440 timed requests, restored folds and intervals")
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('results',type=Path)
 p.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/'fixed/natural.csv')
 a=p.parse_args()
 main(a.results,a.reference)
