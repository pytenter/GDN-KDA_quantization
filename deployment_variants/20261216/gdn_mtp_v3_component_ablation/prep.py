from pathlib import Path
import os,shutil,json,numpy as np,hashlib,ast,sys
src=Path(__file__).resolve().parent
root=src.parents[2]
runs=root/'run'
out=runs/'gdn_mtp_v3_component_ablation_20261216'/'input'
out.mkdir(exist_ok=True,parents=True)
v=runs/'gdn_mtp_utility_v3'
s=runs/'gdn_mtp_stop_value_20261216/data'
online=Path(os.getenv('PUB',root))/'results/gdn_mtp_utility_v3/final_20261216'
old=runs/'gdn_mtp_cost_aware_extended_20261213T1346Z/results/detail-32'
def save(p,name=None):
 shutil.copyfile(p,out/(name or p.name))
for f in ['strict.npz','initial.npz','prior.npz','costs.csv']:save(s/f)
for f in s.glob('speed*.json'):save(f)
for f in ['requests.csv','performance.csv','prompts.json','manifest.json']:save(online/f)
save(v/'fit/final-controller.json')
save(v/'analysis/bench.csv')
for g in ['speed8','speed32']:save(runs/'publication_mtp_20261214/current/results/probe-15/costs'/f'{g}.json',f'prev-{g}.json')
save(root/'results/gdn_mtp_oracle_lock_20261216/P0.csv')
d=np.load(v/'analysis/dev.npz')
for k in 'prefix key n t x'.split():np.testing.assert_equal(d[k],np.load(s/'strict.npz')[k][:2852])
for g,mdl in zip(['speed8','speed32'],['F1','F12']):
 save(v/f'results/cost1/costs/{g}.json')
 for f in range(4):
  save(v/f'fit/logit-{mdl}/o{f}.npz',f'{g}-o{f}.npz')
  save(v/f'analysis/sweep-{g}-{f}.csv')
for f in ['predict3','decide3','signals','interval3','utility_models','refit3','comparisons3','scores3','choose3','freeze_control3','dispatch3','online3','graph_costs','fit_early']:
 save(v/f'src/{f}.py')
vals=[]
for c in json.load(open(old/'plan.json')):
 for r in json.load(open(old/'prefixes'/(c['key']+'.json'))):
  z=sorted(r['rows'],key=lambda d:(d['k'],d['repeat']))
  if len(z)!=45:continue
  vals.append((c['key'],np.array([[x['stages_ms'][k] for x in z] for k in ('proposal','verify_inclusive')]).reshape(2,15,3).mean(2).ravel()))
np.savez_compressed(out/'cal.npz',key=[a for a,b in vals],v=[b for a,b in vals])
(out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
