"""Independent frozen k=7 test. Control features/acceptance/terminal prices shared."""
from pathlib import Path
import numpy as np
import sys
from prepare import read
from plan import write
from fit_early import SEEDS,name,Linear
from corpus import Data
from policy_early import GROUPS,check_cost,orientation
from utility_models import Model,evaluate,predict,stats,cost_params
from baseline_rules import tune,act
from scan_analysis import csvout

def historical(old):
    return Data(old,old.parent/'gdn_query_state_reader_20261213T0556Z',old.parent/'gdn_state_aware_mtp_20261213',True)

def package(d,g,isdev,pr):
    ix=(d.group==g)&(d.role==('development' if isdev else 'test'));c=d.c
    n,t=[c[k][ix].mean(-1) for k in ('n','t')]
    cost=np.column_stack([np.zeros((len(t),2)),t])
    submitted=np.column_stack([np.zeros((len(t),2)),n])
    return dict(x=c['s'][ix],p=pr,n=submitted,t=cost,key=d.key[ix],q=c['q'][ix],prefix=d.hash[ix],
             ctx=np.array([d.prompts[a['key']]['prompt_tokens']+a['position']-1 for a,m in zip(d.meta,ix) if m]))

def ablate(old,root):
    d=historical(old)
    base=read(old/'fit/decision.json')
    prior=read(old/'analysis/offline-policy.json')['test']
    summary=[]; paired=[]
    with np.load(old/'fit/out_of_fold.npz') as arch:
        for g in GROUPS:
            oldg=base['groups'][g];fees=[0.,*check_cost(base['overhead'][g],range(1,7))]
            for s,seed in enumerate(SEEDS):
                trmask=(d.role=='development')&(d.group==g)
                tr={m:arch[name(m,'F')][s,trmask[d.role!='test']] for m in range(1,7)}
                fitted={m:read(old/'fit/frozen'/f'F{m}-{seed}.json')['model'] for m in range(1,7)}
                dev=package(d,g,True,tr)
                test=package(d,g,False,{})
                test['p']=predict(test['x'],fitted)
                cfg=tune(dev,dict(price=cost_params(dev['t'],dev['ctx']),fee=fees,split=base['overhead'][g]['split'],rho=oldg['rho']))
                cfg.update(svip_h=oldg['svip_h'],uncertain_thresholds=oldg['uncertain_thresholds'],dloop=oldg['dloop'])
                configs={'A Fixed-dev':'fixed'+str(3+np.argmax(dev['n'][:,2:].sum(0)/dev['t'][:,2:].sum(0))),
                    'B Confidence':'confidence','C Single acceptance':'once-%s-ratio'%oldg['m'],
                    'D Single utility':'once-%s-utility'%oldg['m'],'F Uncertainty':'uncertain','K Myopic':'myopic',
                    'SVIP optimized':'svip-opt','DLoop 3/6':'dloop','Hibana':'hibana'}
                configs.update({f'E Fixed interval utility b={i}':f'period-{i}-utility' for i in range(1,5)})
                rules={nm:act(me,test,cfg) for nm,me in configs.items()}
                for name0,model in [('G Utility-v1',Model()),('H No observation price',Model(free=True)),
                               ('I Continue one only',Model(steps=(1,))),('J No early lock',Model(lock=False))]:
                    heads=evaluate(model,dev,cfg,train=True,seed=seed)['heads']
                    rules[name0]=evaluate(model,test,cfg,train=False,heads=heads)
                oracle=orientation(test['n'][:,2:],test['t'][:,2:])[1]
                best=max(test['n'][:,2:].sum(0)/test['t'][:,2:].sum(0))
                _,inv=np.unique(test['key'],return_inverse=True)
                w=np.random.default_rng(98521).multinomial(inv.max()+1,np.full(inv.max()+1,1/(inv.max()+1)),10000)
                b=lambda y:w@np.bincount(inv,weights=y)
                def rate(row):
                    j=np.arange(len(inv));k=row['k']-1
                    return b(test['n'][j,k])/b(test['t'][j,k]+row['charge'])
                v=rate(rules['G Utility-v1'])
                for nm,row in rules.items():
                    summary0=stats(row,test)
                    if nm=='G Utility-v1' and seed==SEEDS[0]:
                        assert abs(summary0['tok_s']-prior[g]['methods']['utility']['net'])<1e-6,summary0
                    ci=np.quantile(100*(rate(row)/v-1),[.025,.975])
                    summary.append(dict(group=g,seed=seed,method=nm,**summary0,oracle_fraction=(summary0['tok_s']-best)/(oracle-best),low_vs_v1_pct=ci[0],high_vs_v1_pct=ci[1]))
                    for i,h in enumerate(test['prefix']):
                        paired.append(dict(prefix=h,key=test['key'][i],group=g,method=nm,seed=seed,k=row['k'][i],decision_s=row['charge'][i],
                            actions=' '.join(f'{j}/{a}' for j,a in enumerate(row['path'][i]) if a)))
    csvout(root/'v1/7-8-ablation.csv',summary)
    csvout(root/'v1/7-8-actions.csv',paired)
    print(len(summary),len(paired))
if __name__=='__main__':ablate(*map(Path,sys.argv[1:]))
