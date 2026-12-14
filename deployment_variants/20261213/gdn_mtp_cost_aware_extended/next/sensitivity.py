"""One-factor observation price interventions. Hardware replay times, simulated decisions."""
import sys,json,gzip,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from policy_early import GROUPS
from fit_early import SEEDS,name
from utility_models import train_policy,evaluate,predict,Model,stats,nested_predictions
from baseline_rules import tune,act
from fit_extended import grid,hardware,dataset,take
from scan_analysis import csvout
from v1_ablation import historical,package
from prepare import read

COSTS=(0,.025,.05,.1,.2,.5,1,2,4)

def simulation(tr,te,group,seed,cap,fold,variant,hw=None):
    rows=[]
    fixed='fixed'+str(3+np.argmax(tr['n'][:,2:].sum(0)/tr['t'][:,2:].sum(0)))
    for ms in COSTS:
        price=[0]+[ms*.001]*cap
        p=tune(tr,train_policy(Model(),tr,price,seed))
        def best(names):
            return max(names,key=lambda z:stats(act(z,tr,p),tr)['tok_s'])
        interval=best([f'period-{i}-{kind}' for i in (1,2,3,4) for kind in ('ratio','utility')])
        once=best([f'once-{i}-{kind}' for i in range(1,cap) for kind in ('ratio','utility')])
        tests=[('Fixed',fixed),('SVIP','svip-opt'),('Interval',interval),('Single',once),('Uncertainty','uncertain')]
        acts=[(label,method,act(method,te,p)) for label,method in tests]
        acts.append(('Utility-v1','v1-extension',evaluate(Model(),te,p,train=False,heads=p['heads'])))
        if variant:
            m=grid()[variant]
            v=train_policy(m,tr,price,seed,segments=hw)
            acts.append(('Utility-v2',variant,evaluate(m,te,v,train=False,heads=v['heads'])))
        for label,setting,result in acts:
            s=stats(result,te)
            counts=-result['path'][result['path']<0]
            rows.append(dict(group=group,cap=cap,fold=fold,method=label,setting=setting,seed=seed,
                     simulated_ms=ms,n=len(te['n']),interval_count=counts.size,interval_total=counts.sum(),**s))
    return rows

def voi(te,g,seed,fold,M,variant,cfg,wr):
    policy=evaluate(Model(**cfg['model']),te,cfg,train=False,heads=cfg['heads'])
    for (m,b),z in policy['voi'].items():
        for i,key in enumerate(te['key']):
            v=te['x'][i,m-1]
            wr.writerow([g,M,seed,fold,variant,key,te['prefix'][i],m,b,float(v[0]),float(v[4]),float(v[3]),
                int(z['immediate'][i]),int(policy['path'][i,m]!=0),int(z['chosen'][i]),
                *[float(z[k][i]) for k in ('paid','free','realized','without_fee','hindsight')]])

def run(d,old,mode):
    torch.set_num_threads(1)
    dest=d/'sensitivity'/mode
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    with gzip.open(dest/'voi.csv.gz','wt',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('group,cap,seed,fold,variant,key,prefix,m,b,confidence,entropy,margin,immediate,visited,chosen,predicted_net,predicted_gross,realized_net,realized_gross,hindsight'.split(','))
        if mode=='historical':
            data=historical(old)
            with np.load(old/'fit/out_of_fold.npz') as a:
                for g in GROUPS:
                    dev=(data.role=='development')&(data.group==g)
                    for s,seed in enumerate(SEEDS):
                        tr=package(data,g,True,{m:a[name(m,'F')][s,dev[data.role!='test']] for m in range(1,7)})
                        te=package(data,g,False,{})
                        te['p']=predict(te['x'],{m:read(old/'fit/frozen'/f'F{m}-{seed}.json')['model'] for m in range(1,7)})
                        fees=read(old/'fit/decision.json')['overhead'][g]['actual_checks']
                        p=train_policy(Model(),tr,[0]+[fees[str(i)] for i in range(1,7)],seed)
                        voi(te,g,seed,'old-test',7,'Utility-v1',p,writer)
                        rows+=simulation(tr,te,g,seed,7,'old-test',None)
                        print('simulation historical',g,seed,flush=True)
        else:
            cap=int(mode)
            cfgdir=d/'fit'/f'k{cap}'
            frozen=read(cfgdir/'controller.json')
            ds=dataset(d,cap)
            for seed in SEEDS:
                for fold,mask,pr in nested_predictions(ds,cap,seed,cfgdir/'oof'):
                    if fold==4:break
                    for g in GROUPS:
                        this=ds['group']==g
                        tr=take(ds,mask&this,pr);te=take(ds,~mask&this,pr)
                        assert not set(tr['key'])&set(te['key'])
                        hw=hardware(d,g,cap)
                        best=frozen['groups'][g]['winner']
                        for v,nm in [('v1-extension','Utility-v1'),(best,'Utility-v2')]:
                            p=train_policy(grid()[v],tr,hw['fees'],seed,segments=hw)
                            voi(te,g,seed,fold,cap,nm,p,writer)
                        rows+=simulation(tr,te,g,seed,cap,fold,best,hw)
                        print('simulation',cap,g,seed,fold,flush=True)
    csvout(dest/'by-fold.csv',rows)
    groups=defaultdict(list);fixed={};table=[]
    for r in rows:groups[r['group'],r['simulated_ms'],r['method']].append(r)
    for (g,ms,m),part in groups.items():
        total=lambda f:sum(t[f] for t in part)
        mean=lambda f:sum(t[f]*t['n'] for t in part)/total('n')
        rate=total('tokens')/total('seconds')
        if m=='Fixed':fixed[g,ms]=rate
        table.append(dict(group=g,cap=part[0]['cap'],method=m,simulated_ms=ms,checks=mean('checks'),
             interval=total('interval_total')/total('interval_count') if total('interval_count') else None,
             avg_k=mean('avg_k'),tok_s=rate,improvement_pct=100*(rate/fixed[g,ms]-1)))
    csvout(dest/'9-simulated-price.csv',table)
    bins(dest)

def bins(dest):
    agg=defaultdict(lambda:np.zeros(9))
    with gzip.open(dest/'voi.csv.gz','rt') as f:
        for z in csv.DictReader(f):
            values=np.array([1]+[float(z[k]) for k in ('predicted_net','predicted_gross','realized_net','realized_gross','hindsight','chosen','immediate','visited')])
            for x,cut in [('confidence',[.5,.7,.9,.95,.99]),('entropy',[.1,.3,.5,1.,2.,4.]),('margin',[.5,1.,2.,4.,8.])]:
                v=float(z[x]);j=sum(v>=q for q in cut)
                label=f'{cut[j-1] if j else 0}-{cut[j] if j<len(cut) else "inf"}'
                common=(z['group'],z['cap'],z['variant'],z['m'],z['b'],x,label)
                agg[common+('all',)]+=values
                if z['chosen']=='1' and z['visited']=='1':agg[common+('executed',)]+=values
    rows=[]
    for (g,M,v,m,b,x,t,scope),a in agg.items():
        rows.append(dict(group=g,cap=M,variant=v,m=m,b=b,feature=x,bin=t,subset=scope,
            prefix_seed_count=int(a[0]),**dict(zip(('pred_net','pred_gross','actual_net','actual_gross','hindsight','continued','lock_depth','visited'),a[1:]/a[0]))))
    csvout(dest/'voi-bins.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
