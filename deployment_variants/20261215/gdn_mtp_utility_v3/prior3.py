"""Read-only audit and OOF replay on the 15-column common-prefix archive."""
from pathlib import Path
import json, os, csv, numpy as np, time, torch
from prepare import file_hash,read
from plan import write
from scan_analysis import read_run,oracle,csvout
from fit_extended import grid,hardware,take
from utility_models import folds,evaluate,train_policy,stats
from baseline_rules import tune,act
torch.set_num_threads(1)
old=Path('old')
out=Path('analysis')
cfg=read(old/'fit/k15/controller.json')
run=old/'results/scan-32'
data,exc,check=read_run(run)
assert len(data)==2852 and len(exc)==40
keys=sorted(data)
ds={k:np.array([f(data[j]) for j in keys]) for k,f in dict(key=lambda v:v['key'],group=lambda v:v['g'],ctx=lambda v:v['prompt']+v['pos']-1,x=lambda v:v['x'],n=lambda v:v['n'],t=lambda v:v['t'].mean(1)).items()}
ds['x']=ds['x'].astype('f');ds['prefix']=np.array(keys)
ds['y']=ds['n'][:,-1:]>np.arange(1,16)
assert ds['x'].shape==(2852,15,8) and set(ds['key'])=={a['key'] for a in read(old/'revisit.json')['prompts'] if a['role']=='development'}
with np.load(old/'fit/k15/oof-446.npz') as ar:assert np.array_equal(ar['prefix'],ds['prefix'])
np.savez_compressed(out/'dev.npz',**ds)
checked=[];all_cost=[];excluded={r['prefix']:r for r in exc}
for c in read(run/'plan.json'):
 for f in read(run/'prefixes'/(c['key']+'.json')):
    for r in f['rows']:
        real=r['raw_output']; ref=r['reference_raw_output']
        fork=next((i+1 for i,(a,b) in enumerate(zip(real,ref)) if a!=b),min(len(real),len(ref))+1 if real!=ref else '')
        checked.append([c['group'],c['key'],f['hash'],f['position'],int(f['hash'] in data),r['k'],r['repeat'],r['graph_width'],r['accepted'],len(real),len(ref),fork,r['gpu_ms'],r['wall_ns']])
assert len(checked)==130140
import gzip
with gzip.open(out/'all-prefixes.csv.gz','wt',newline='') as t:
 w=csv.writer(t); w.writerow('group key prefix position strict k repeat width L N reference_N fork gpu_ms wall_ns'.split());w.writerows(checked)
csvout(out/'excluded.csv',exc)
for group in ['speed8','speed32']:
 ix=ds['group']==group
 kd,rho=oracle(ds['n'][ix],ds['t'][ix])
 print(group,ix.sum(),'oracle',rho,flush=True)
 for k in range(1,16):
    for strict in (0,1):
        a=[r for r in checked if r[0]==group and r[5]==k and r[4]>=strict]
        all_cost.append(dict(group=group,scope='strict' if strict else 'all',k=k,repeats=len(a),prefixes=len(a)//3,N=np.mean([x[9] for x in a]),gpu_ms=np.mean([x[-2] for x in a]),wall_ms=np.mean([x[-1] for x in a])/1e6,tok_s=sum(x[9] for x in a)*1e9/sum(x[-1] for x in a)))
csvout(out/'fixed.csv',all_cost)
outer=folds(ds['key'])
records=[]; reproduce=[]
print('validating V2 and its gate controls',flush=True)
for o in range(4):
 z=next((old/'fit/k15/oof').glob(f'K15-446-o{o}-*.npz'))
 with np.load(z) as p:probs={int(m):p[m] for m in p.files}
 for g in ('speed8','speed32'):
    keep=ds['group']==g
    tr=take(ds,keep&(outer!=o),probs);va=take(ds,keep&(outer==o),probs)
    assert not set(tr['key'])&set(va['key'])
    sel=cfg['groups'][g]['winner']
    hw=hardware(old,g,15)
    info=tune(tr,train_policy(grid()['v1-extension'],tr,hw['fees'],446,segments=hw))
    model=grid()[sel]; ctl=train_policy(model,tr,hw['fees'],446,segments=hw)
    pred=evaluate(model,va,ctl,train=False,heads=ctl['heads'])
    targets={'v2':pred,'dloop-full':act('dloop-full',va,info),'svip-opt':act('svip-opt',va,info)}
    for method,z in targets.items():
        ref=next(x for x in read(old/'fit/k15/oof-progress-446.json') if x['group']==g and x['fold']==o and x['name']==(sel if method=='v2' else method))
        new=stats(z,va)['tok_s']; reproduce.append(dict(group=g,fold=o,method=method,original=ref['tok_s'],reconstruction=new,diff=new-ref['tok_s']))
        print(g,o,method,ref['tok_s'],new,flush=True)
    kfix=(tr['n'].sum(0)/tr['t'].sum(0)).argmax()+1
    targets['fixed']=act('fixed'+str(kfix),va,info)
    _,rho=oracle(tr['n'],tr['t'])
    n,t=va['n'],va['t']
    optimum=(n-rho*t).argmax(1)+1
    for i in range(len(n)):
        k0=optimum[i]
        for method,z in targets.items():
            k=z['k'][i]; K=k-1; L=n[i,-1]-1; N=n[i,K]; sec=t[i,K]; fee=z['charge'][i]
            actions=z['path'][i]; b=[int(-x) for x in actions if x<0]
            loss=n[i,k0-1]-N-rho*(t[i,k0-1]-sec)
            records.append(dict(group=g,key=va['key'][i],prefix=va['prefix'][i],fold=o,method=method,confidence=va['x'][i,0,0],k=k,oracle=k0,fixed=kfix,oracle_bin=next(q for q,a in [('1-2',2),('3-4',4),('5-7',7),('8-11',11),('12-15',15)] if k0<=a),available=L,accepted=N-1,N=N,wasted=k+1-N,missed=max(0,L-k),checks=np.count_nonzero(actions),gaps=b,wall_ms=1000*sec,predicted_cost_us=fee*1e6,adjusted_ms=(sec+fee)*1000,depth_loss=loss,execution_loss=rho*fee,total_loss=loss+rho*fee))
csvout(out/'p0-prefix.csv',records);csvout(out/'p0-reproduction.csv',reproduce)
write(out/'prior.done',dict(check=check,excluded=len(exc),sha=file_hash(out/'dev.npz'),controller=file_hash(old/'fit/k15/controller.json'),max_abs_error=max(abs(x['diff']) for x in reproduce)))
