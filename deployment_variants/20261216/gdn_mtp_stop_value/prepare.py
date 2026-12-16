"""Local archive import only. All subsequent steps work from the standalone data directory."""
from pathlib import Path
import json,numpy as np,csv,ast,gzip,hashlib,shutil,os,subprocess,sys
from collections import Counter
S=Path(__file__).resolve().parent
V,J,L,OUT,R=[Path(os.environ[k]) for k in ('V','J','L','OUT','R')]
O=R/'data'; root=R.parents[1]
rd=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
used={}
def mark(f):
 used[str(f.relative_to(root))]=sha(f);return f
def read(f):return rd(mark(f))
def arr(f):
 with np.load(mark(f)) as a:return dict(a)
def rows(f):
 with (gzip.open(mark(f),'rt') if str(f).endswith('.gz') else mark(f).open()) as h:return list(csv.DictReader(h))
def save(f,x):f.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=1))
for file in ['manifest.json','table1.csv','table2.csv','table3.csv','table4.csv','table5.csv','paired.csv','contrasts.csv','headroom.csv','cost_curve.csv','utility_partition.csv','P0.csv','mechanism.csv','costs.csv']:
 mark(OUT/file)
for file in ['prefix-keys.csv','actions.csv.gz','counterfactuals.csv.gz','raw-clocks.csv.gz','path-audit.csv','prefixes.csv','extra_controls.csv','policy.npz','survival.npy','panel.npz']:mark(L/file)
mark(next(OUT.glob('*.zip')))
for file in ['scores3','sweep3','prior3','comparisons3','refit3','interval3','predict3','decide3']:mark(V/'src'/(file+'.py'))
for file in ['historyR','datasetR','trainS','evalS','jointR']:mark(J/'repriced/src'/(file+'.py'))
# Keep only the CPU dependencies of the historical model fitter, verbatim functions.
blocks=['import numpy as np,torch','from dataclasses import dataclass','from hashlib import sha256','from copy import deepcopy','from collections import Counter','torch.set_num_threads(1)']
for name,items in [('signals','vector'),('fit_early','Linear standard fit'),('utility_models','folds'),('predict3','features tensor trained bind apply survival'),('decide3','init score design policy'),('refit3','ridge entry estimate take fit')]:
 src=mark(V/'src'/(name+'.py')).read_text()
 for x in ast.parse(src).body:
  if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in items.split():
   body=ast.get_source_segment(src,x).replace('from predict3 import apply,bind','pass').replace('from predict3 import bind','pass')
   if name=='refit3':body=body.replace('def fit(','def fit3(')
   blocks.append(('@dataclass\n' if x.name=='Linear' else '')+body)
(S/'frozen.py').write_text('\n\n'.join(blocks)+'\n')
a=arr(L/'panel.npz');valid=np.flatnonzero(a['L']>=0);i=valid[np.lexsort((a['prefix'][valid],a['panel'][valid]))]
D={k:v[i] for k,v in a.items()}
P=np.load(L/'survival.npy')[i];b={k:v[i] for k,v in arr(L/'policy.npz').items()}
ds=arr(V/'analysis/dev.npz')
assert np.array_equal(ds['prefix'],D['prefix'][:2852])
assert np.array_equal(ds['n'],D['n'][:2852]) and np.array_equal(ds['x'],D['x'][:2852])
index={(a,h):j for j,(a,h) in enumerate(zip(D['panel'],D['prefix']))}
def ix(r):return index[r['panel'],r['prefix']]
w=np.full((len(i),15,3),np.nan)
for r in rows(L/'raw-clocks.csv.gz'):
 if r['reason']:continue
 j=ix(r); assert int(r['N'])==D['n'][j,int(r['k'])-1]
 w[j,int(r['k'])-1,int(r['repeat'])]=int(r['wall_ns'])*1e-9
assert np.allclose(np.nanmean(w,2),D['t'],atol=1e-12,rtol=0)
D['clocks']=w
plan=read(V.parent/'gdn_mtp_cost_aware_extended_20261213T1346Z/results/scan-32/plan.json')
f=O/'tasks.json'
if not f.exists():
 import pyarrow.parquet as pq
 tasks={}
 for g in (8,32):
  z=next((root/'run').glob(f'*/inputs/throughput_{g}k.parquet'))
  for r in pq.read_table(mark(z),columns=['question_id','category','sub_category']).to_pylist():
   if r['category']=='low_entropy' and r['question_id'] in {v['prompt_id'] for v in plan}:tasks[r['question_id']]=r['sub_category']
 save(f,tasks)
tasks=rd(f);ref={v['prompt_id']:v['archived_output_tokens'] for v in plan}
D['task']=np.array([tasks[h] for h in D['prompt_id']]);D['length']=np.array([ref[h] for h in D['prompt_id']])
print(Counter(D['task']),len(tasks))
F=arr(J/'repriced/analysis/focus.npz');p={h:j for j,h in enumerate(F['prefix'])}
D['hist']=np.zeros((len(i),12));D['round']=np.full(len(i),-1)
paths=read(J/'repriced/analysis/focus-paths.json')
for key,path in paths.items():
 f=J/path;req=read(f.parent.parent/'requests'/f.name)
 assert sha(f)==req['rounds_sha256']
 for r in read(f):
  h=r.get('label',{}).get('prefix_sha')
  if ('V4',h) not in index:continue
  j=index['V4',h];u=p[h];assert F['timed'][u] and F['key'][u]==key and F['ctx'][u]==r['pos']
  D['hist'][j]=F['H'][u,[0,1,2,3,48,51,56,57,58,63,65,66]]
  D['round'][j]=r['trajectory_round'];D['length'][j]=len(req['ids'])
assert (D['round'][2852:]>=0).all() and np.isfinite(D['hist']).all()
assert not D['hist'][D['round']==0].any()
med={}
for row in rows(J/'repriced/analysis/fastprice-components.csv'):
 if row['name']=='native_feedback':med.setdefault(row['mode'],[]).append(float(row['wall_us']))
histfee={k:max(0,np.median(v)-np.median(med['none'])) for k,v in med.items()};print(histfee)
save(O/'history-price.json',histfee)
old={(x['prefix'],x['method']):x for x in rows(V/'analysis/p0-prefix.csv')}
alt={(x['panel'],x['prefix'],x['method']):x for x in rows(L/'extra_controls.csv')}
aux={(x['prefix'],x['method']):x for x in rows(J/'repriced/analysis/selection-controls.csv')}
legacy={}
for meth in ['svip-opt','dloop-full','v2']:
 z=[]
 for j,h in enumerate(D['prefix']):
  if j<2852:
   r=old[h,meth];z.append((int(r['k']),float(r['predicted_cost_us'])*1e-6,int(r['checks'])))
  else:
   r=alt['V4',h,meth] if meth=='v2' else aux[h,meth];z.append((int(r['k']),float(r.get('charge',r.get('fee'))),-1))
 legacy[meth]=np.array(z)
changes=rows(L/'counterfactuals.csv.gz')
for meth in ['B0','B1','B2','B3','B4','B5','B6','A3','A9']:
 z=np.zeros((len(i),4))
 for x in changes:
  if x['method']==meth:z[index[x['panel'],x['prefix_id']]]=[x[v] for v in ('k','sec','checks','N')]
 assert (z[:,0]>0).all();legacy[meth]=z
for g in ['speed8','speed32']:
 for fold in range(4):
  q=L/f'cache/{g}-{fold}.json'
  shutil.copy(mark(q),O/q.name)
  q=L/f'cache/{g}-{fold}-logit.json';shutil.copy(mark(q),O/q.name)
np.savez_compressed(O/'strict.npz',**D)
np.savez_compressed(O/'initial.npz',P=P,**b)
np.savez_compressed(O/'prior.npz',**legacy)
for name in ['P0','table1','table4','costs']:shutil.copy(OUT/(name+'.csv'),O/(name+'.csv'))
save(O/'sources.json',used)
