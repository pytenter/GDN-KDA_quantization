"""Read-only archive identification, component costs and V3 closure status."""
from prepare import *
from plan import write
from scan_analysis import oracle,csvout
from collections import defaultdict
import numpy as np,statistics as st,os
pr=Path('v3');an=Path('analysis')
ds=np.load(pr/'analysis/dev.npz')
assert read(pr/'analysis/prior.done')['sha']==file_hash(pr/'analysis/dev.npz')
stop=read(pr/'ops/v3-stop-inventory.json')
assert stop['live']==[]
meta=read(Path('panel/metadata.json'))
assert all(meta[k]['role'] in ('pilot','extend') for k in ds['key'])
paths=['analysis/dev.npz','analysis/p0-prefix.csv','fit/dev-controller.json','fit/final-controller.json','fit/frozen-selection.json','ops/v3-stop-inventory.json','ops/v3-stop-owners.json','ops/driver.exit','panel/seal.json']
ledger={s:file_hash(pr/s) for s in paths}
for p in pr.glob('results/*'):
 if not (p/'manifest.json').exists():continue
 for f in p.glob('**/*.json'):ledger[str(f.relative_to(pr))]=file_hash(f)
write(Path('checks/v3-inputs.json'),ledger)
write(Path('checks/v3-closure.json'),dict(**stop,core_expected=64*2*3*14,full_expected=96*2*3*14,formal_finished=False))
cost=[];rows=[];phases=[]
for g in DATASETS:
 raw=Path('old/results/detail-32');parts=defaultdict(list)
 for case in read(raw/'plan.json'):
    if case['group']!=g:continue
    for fork in read(raw/'prefixes'/(case['key']+'.json')):
        for r in fork['rows']:parts[r['k']].append(r['stages_ms'])
 I=ds['group']==g;n,t=ds['n'][I],ds['t'][I];idx=np.arange(len(n))
 best=int((n.sum(0)/t.sum(0)).argmax());k,rho=oracle(n,t)
 gain=(n[idx,k]-n[:,best])-rho*(t[idx,k]-t[:,best])
 print(g,len(n),best+1,n[:,best].sum()/t[:,best].sum(),rho,flush=True)
 for title,selection in [('all',k>=0),('1-2',k<2),('3-4',(2<=k)&(k<4)),('5-7',(4<=k)&(k<7)),('8-11',(7<=k)&(k<11)),('12-15',k>=11)]:
    rows.append(dict(group=g,oracle_depth=title,prefixes=int(selection.sum()),fixed_k=best+1,fixed=n[:,best].sum()/t[:,best].sum(),oracle=rho,gain_share=gain[selection].sum()/gain.sum(),mean_L=(n[selection,-1]-1).mean()))
 doc=read(Path('v3/results/cost1/costs')/(g+'.json'))
 for j in range(1,16):
    costs=dict(group=g,k=j,prefixes=len(n),raw_s=t[:,j-1].mean(),profiled=len(parts[j]))
    for key in ('proposal','target_graph','verify_inclusive','commit','extend','gdn_flush'):
        costs[key+'_ms']=st.median(x[key] for x in parts[j]) if parts[j] else ''
    cost.append(costs)
 for key in sorted(set(ds['key'][I])):
    i=ds['key']==key;phases.append(dict(group=g,key=key,prefixes=int(i.sum()),mean_context=ds['ctx'][i].mean()))
csvout(an/'01-oracle.csv',rows);csvout(an/'cost-components.csv',cost);csvout(an/'prior-prompts.csv',phases)

