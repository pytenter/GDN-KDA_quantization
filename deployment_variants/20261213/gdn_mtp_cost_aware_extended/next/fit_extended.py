"""Nested grouped tuning. A free-running test receipt is never a fitting input."""
from pathlib import Path
import numpy as np
from argparse import ArgumentParser
from collections import defaultdict
import sys,os
from time import perf_counter
from dataclasses import replace,asdict
from prepare import read,file_hash
from plan import write
from utility_models import *
from baseline_rules import tune,act
from replay_checks import seal
from graph_costs import prices
from scan_analysis import csvout

def grid():
    base=Model()
    candidates={'v1-extension':base,'rho-once':replace(base,rho_mode='once'),
                'rho-iterated':replace(base,rho_mode='dinkelbach'),
                'Ridge5':replace(base,alpha=5.),'Ridge500':replace(base,alpha=500.),
                'piecewise':replace(base,kind='piece'),
                'advantage':replace(base,advantage=True),'value-oof':replace(base,oof=True),
                'context':replace(base,cost='context'),
                'segments':replace(base,cost='segments'),'pieces':replace(base,cost='pieces'),
                'advantage-oof':replace(base,advantage=True,oof=True),
                'rho-iterated-oof':replace(base,rho_mode='dinkelbach',oof=True)}
    for v in ('16','32','64','32x32'):candidates['MLP'+v]=replace(base,kind='mlp'+v)
    return candidates

def dataset(d,cap):
    from scan_analysis import read_run
    data,_,check=read_run(d/'results'/('scan-16' if cap==7 else 'scan-32'))
    h=sorted(data)
    r=[data[k] for k in h]
    out=dict(key=np.array([v['key'] for v in r]),ctx=np.array([v['prompt']+v['pos']-1 for v in r]),
        group=np.array([v['g'] for v in r]),prefix=np.array(h),x=np.stack([v['x'] for v in r]).astype(np.float32),
        n=np.stack([v['n'] for v in r]),t=np.stack([v['t'] for v in r]).mean(2))
    out['y']=out['n'][:,-1:]>np.arange(1,cap+1)
    assert out['x'].shape==(len(r),cap,8)
    assert all((out['group']==g).sum()>=256 for g in ('speed8','speed32'))
    return out

def take(d,ix,p):
    return dict(**{k:z[ix] for k,z in d.items()},p={m:z[ix] for m,z in p.items()})

def cost(old,g,cap,stage=None):
    ref=read(old/'fit/decision.json')['overhead'][g]
    checks=ref['actual_checks']
    return [0.]+[checks[str(min(i,6))] for i in range(1,cap+1)]

def hardware(d,g,cap):
    path=d/'results'/f'probe-{cap}'/'costs'/(g+'.json')
    doc=read(path)
    assert doc['depth']==cap and doc['group']==g and doc['same_chain']
    return prices(doc)

def stopsets(M):
    yield from [f'once-{m}-{form}' for m in range(1,M) for form in ('ratio','utility')]
    yield from [f'period-{b}-{form}' for b in range(1,5) for form in ('ratio','utility')]
    yield from ('confidence','uncertain','svip-opt','dloop','dloop-full','myopic')

def rowstats(v,data):
    j=np.arange(len(v['k'])); k=v['k']-1
    return data['n'][j,k],data['t'][j,k]+v['charge']

def controller(d,old,cap,seed):
    cfgdir=d/'fit'/f'k{cap}'
    cfgdir.mkdir(parents=True,exist_ok=True)
    ds=dataset(d,cap);candidates=grid()
    report=[];timings=[];logs=[];predfiles={}
    for fold,mask,pr in nested_predictions(ds,cap,seed,cfgdir/'oof'):
        if fold==4:
            np.savez_compressed(cfgdir/f'oof-{seed}.npz',prefix=ds['prefix'],**{str(k):v for k,v in pr.items()})
            for m,linear in train_prob(ds['x'],ds['y'],seed).items():
                predfiles[m]=linear
            break
        for g in ['speed8','speed32']:
            this=ds['group']==g
            tr=take(ds,mask&this,pr);va=take(ds,~mask&this,pr)
            assert not set(tr['key'])&set(va['key'])
            hw=hardware(d,g,cap);fee=hw["fees"]
            start=perf_counter()
            for label,cand in candidates.items():
                params=train_policy(cand,tr,fee,seed,segments=hw)
                if label=='v1-extension':cfg=tune(tr,params)
                actions=evaluate(cand,va,params,train=False,heads=params['heads'])
                report.append(dict(seed=seed,fold=fold,group=g,name=label,**stats(actions,va)))
                for z in params['trajectory']:logs.append(dict(seed=seed,fold=fold,group=g,name=label,**z))
                for m,a in params['heads'].items():
                    timings.append(dict(seed=seed,fold=fold,group=g,name=label,m=m,parameters=a['n_param'],training_s=a['fit_seconds']))
            for name0 in stopsets(cap):
                actions=act(name0,va,cfg)
                report.append(dict(seed=seed,fold=fold,group=g,name=name0,**stats(actions,va)))
            print('nested',cap,seed,fold,g,round(perf_counter()-start,2),flush=True)
        write(cfgdir/f'oof-progress-{seed}.json',report)
    csvout(cfgdir/f'tuning-{seed}.csv',report)
    csvout(cfgdir/f'iterations-{seed}.csv',logs)
    csvout(cfgdir/f'training-{seed}.csv',timings)
    write(cfgdir/f'acceptance-{seed}.json',predfiles)

def select(d,old,cap):
    cfgdir=d/'fit'/f'k{cap}'
    ds=dataset(d,cap)
    out=dict(cap=cap,models=read(cfgdir/'acceptance-446.json'),groups={},seeds=list(SEEDS))
    candidates=grid()
    metrics=[]
    for s in SEEDS:metrics+=read(cfgdir/f'oof-progress-{s}.json')
    for g in ('speed8','speed32'):
        by=defaultdict(list)
        for x in metrics:
            if x['group']==g:by[x['name']].append(x)
        assert all(len(v)==12 for v in by.values())
        agg={k:sum(x['tokens'] for x in v)/sum(x['seconds'] for x in v) for k,v in by.items()}
        # Mandatory control v1 has its own reserved evaluation.
        best=max((k for k in candidates if k!='v1-extension'),key=agg.get)
        once=max((k for k in agg if k.startswith('once-')),key=agg.get)
        interval=max((k for k in agg if k.startswith('period-')),key=agg.get)
        a=ds['group']==g
        for seed in SEEDS:
            with np.load(cfgdir/f'oof-{seed}.npz') as p:
                assert np.array_equal(p['prefix'],ds['prefix'])
                tr=take(ds,a,{int(k):p[k] for k in p.files if k!='prefix'})
            hw=hardware(d,g,cap);f=hw["fees"]
            v1=tune(tr,train_policy(Model(),tr,f,seed))
            v2=train_policy(candidates[best],tr,f,seed,segments=hw)
            dev_best=int((tr['n'][:,2:].sum(0)/tr['t'][:,2:].sum(0)).argmax())+3
            info=dict(utility=v1,v2=v2,winner=best,best_k=dev_best,single=once,interval=interval,validation=agg)
            write(cfgdir/f'policy-{g}-{seed}.json',info)
            if seed==446:out['groups'][g]=info
    out['data_seal']=file_hash(d/'strict-dev.json')
    out['selection']='Aggregate outer OOF token totals over seconds across four prompt folds and three seeds. Runtime seed 446.'
    seal(out,ds,cfgdir/'controller.json')
    print([(g,v['best_k'],v['winner'],v['single'],v['interval']) for g,v in out['groups'].items()])

def probe(d,old,cap,ds=None,store=None):
    # Not an evaluation controller. Collect hardware prices before nested fitting.
    if store is None:store=d/'fit'/f'k{cap}'
    store.mkdir(parents=True,exist_ok=True)
    ds=dataset(d,cap) if ds is None else ds
    models=train_prob(ds['x'],ds['y'],446)
    pr=predict(ds['x'],models)
    cfg=dict(cap=cap,models=models,groups={},purpose='microbenchmark only')
    for g in ('speed8','speed32'):
        tr=take(ds,ds['group']==g,pr)
        v1=tune(tr,train_policy(Model(),tr,cost(old,g,cap),446))
        v2=train_policy(Model(advantage=True,kind='mlp16'),tr,cost(old,g,cap),446)
        cfg['groups'][g]=dict(utility=v1,v2=v2,single='once-3-utility',interval='period-2-utility',best_k=5)
    seal(cfg,ds,store/'probe.json')
    return cfg

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('cap',type=int,choices=[7,15])
    parser.add_argument('--stage',choices=['probe','train','select','all'],default='all')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='probe':
        probe(args.root,args.prior,args.cap);sys.exit()
    if args.stage!='select':
        for seed in SEEDS: controller(args.root,args.prior,args.cap,seed)
    if args.stage!='train':select(args.root,args.prior,args.cap)
