"""P0. Rebuild frozen actions and validate them against the original paired archives."""
from base import *
torch=legacy()
import predict3,decide3,refit3,utility_models as um,graph_costs,scan_analysis,baseline_rules
from policy import signals
def compare():
    a=arrays(Z/'panel.npz');p=np.load(Z/'survival.npy')
    total=len(p)
    shapes=(total,15)
    best,action,forced,static,early=[np.zeros(shapes,int) for _ in range(5)]
    trigger=np.zeros(shapes,bool);gains=np.full(shapes+(2,),np.nan)
    discrepancies=[]; checks=[]
    v4={(r['prefix'],r['method']):r for r in rows(R/'analysis/selection-controls.csv')}
    for g in G:
        sel=cfg['chosen'][g]
        for f in range(4):
            idx=np.flatnonzero((a['group']==g)&(a['fold']==f))
            spec=read(Z/f'cache/{g}-{f}.json')
            sched=sel['controls']['static'];assert spec['steps']==[1,2]
            old={(x['prefix'],x['method']):x for x in rows(U/f'analysis/ablation-{g}-{f}.pairs.csv.gz') if x['candidate']==sel['candidate']}
            test=refit3.take(a,p,idx)
            for m in range(1,15):
                b=refit3.entry(spec,m)
                pp=test['p'][:,m-1]
                k,v,h,gap=decide3.score(pp,b)
                best[idx,m]=k.numpy()
                r=len(b['options'])
                if r:
                    raw=predict3.apply(b['value'],decide3.design(pp,m,v,h,gap))
                    if spec['kind']=='D4':raw=raw[:,:r]-spec['guard']*raw[:,r:].clamp_min(0).sqrt()
                    gains[idx,m,:r]=raw.numpy()
                for array,mode in [(action,'free'),(forced,'one'),(early,'noearly'),(static,'static')]:
                    s=dict(spec,restrict=mode,schedule=refit3.SCHEDULES[int(sched[-1])])
                    array[idx,m]=decide3.policy(pp,m,s,b).numpy()
            q=np.load(Z/f'cache/{g}-{f}-trigger.npy')
            trigger[idx,1:]=np.any(signals(a['x'][idx])[:,:14]>q[:14],-1)
            for arr,name,mode in [(action,'adaptive','free'),(forced,'forced','one'),(early,'noearly','noearly'),(static,sched,'static')]:
                z=refit3.estimate(test,dict(spec,restrict=mode,schedule=refit3.SCHEDULES[int(sched[-1])]))
                for j,i in enumerate(idx):
                    if a['L'][i]<0:continue
                    m=1;acts=[]
                    while True:
                        ac=arr[i,m];acts.append(ac)
                        if ac>0:break
                        assert ac<0;m-=ac
                    k=int(z['k'][j]);fee=float(z['fee'][j])
                    assert k==ac and np.array_equal(acts,[int(x) for x in z['path'][j] if x])
                    panel=a['panel'][i];pref=a['prefix'][i]
                    if panel=='V3':
                        r=old[pref,name];path=' '.join(map(str,acts))
                        match=path==r['actions'] and int(r['k'])==k and float(r['N'])==a['n'][i,k-1] and abs(float(r['sec'])-float(z['sec'][j]))<1e-7
                    else:
                        if mode not in ['free','static']:continue
                        r=v4[pref,'V3' if mode=='free' else 'static'];path=' '.join(map(str,acts))
                        match=int(r['k'])==k and abs(float(r['charge'])-fee)<1e-7
                    if not match:discrepancies.append(dict(prefix=pref,panel=panel,rule=name,orig_k=r['k'],new_k=k,orig_path=r.get('actions'),new_path=path))
                    checks.append(dict(panel=panel,group=g,fold=f,method=name,prefix=pref,original_k=r['k'],new_k=k,agree=match))
    write(Z/'path-audit.csv',checks)
    if discrepancies:write(O/'discrepancies.csv',discrepancies)
    print('action checks',len(checks),'mismatches',len(discrepancies),discrepancies[:3])
    np.savez_compressed(Z/'policy.npz',best=best,action=action,forced=forced,static=static,early=early,trigger=trigger,gains=gains)
def prior():
    # Prior V2 implementation uses the original controls' own hardware measurements.
    d=arrays(U/'analysis/dev.npz');cv=um.folds(d['key'])
    old=rows(U/'analysis/p0-prefix.csv')
    checks=[];results=[];other=[];a=arrays(Z/"panel.npz")
    for f in range(4):
        probs={int(m):v for m,v in arrays(next((V2/'oof').glob(f'K15-446-o{f}-*.npz'))).items()}
        for g in G:
            sub=d['group']==g
            def take(mask):
                return dict(**{k:z[mask] for k,z in d.items()},p={m:z[mask] for m,z in probs.items()})
            tr=take(sub&(cv!=f));te=take(sub&(cv==f))
            assert not set(tr['key'])&set(te['key'])
            book=graph_costs.prices(read(PROBE/(g+'.json')))
            train=lambda model:um.train_policy(model,tr,book['fees'],446,segments=book)
            info=baseline_rules.tune(tr,train(um.Model()))
            model=um.Model(**cfg['groups'][g]['v2']['model'])
            ctl=train(model)
            ix=(a['group']==g)&(a['fold']==f)
            inp={k:v[ix] for k,v in a.items()}
            # Prior V2 uses the same unaugmented logistic heads as F1.
            h=read(Z/f'cache/speed8-{f}-logit.json')
            inp['p']=um.predict(inp['x'],{m:dict(mean=z['mu'],std=z['sd'],w=z['layers'][0][0],b=z['layers'][0][1]) for m,z in h.items()})
            for method in ('v2','svip-opt','dloop-full'):
                b=um.evaluate(model,inp,ctl,train=False,heads=ctl['heads']) if method=='v2' else baseline_rules.act(method,inp,info)
                for j,hsh in enumerate(inp['prefix']):
                    other.append(dict(panel=inp['panel'][j],prefix=hsh,method=method,k=b['k'][j],fee=b['charge'][j]))
            for name in ['v2','svip-opt','dloop-full']:
                z=um.evaluate(model,te,ctl,train=False,heads=ctl['heads']) if name=='v2' else baseline_rules.act(name,te,info)
                ref={r['prefix']:r for r in old if r['group']==g and int(r['fold'])==f and r['method']==name}
                assert len(ref)==len(te['key'])
                hits=0
                for i,h in enumerate(te['prefix']):
                    k=z['k'][i];fee=z['charge'][i]
                    if k==int(ref[h]['k']) and abs(float(ref[h]['predicted_cost_us'])*1e-6-fee)<1.e-8:hits+=1
                    results.append(dict(group=g,fold=f,prefix=h,method=name,k=k,fee=fee))
                t0=next(float(x['original']) for x in rows(U/'analysis/p0-reproduction.csv') if x['group']==g and int(x['fold'])==f and x['method']==name)
                t1=um.stats(z,te)['tok_s']
                checks.append(dict(group=g,fold=f,method=name,total=len(ref),matched=hits,archived=t0,recomputed=t1,diff=t1-t0))
    write(Z/'extra_controls.csv',other)
    write(O/'legacy_checks.csv',checks);write(Z/'prior_recomputed.csv',results)
    print('V2, SVIP, DLoop comparison',sum(r['total']-r['matched'] for r in checks),'differences',max(abs(r['diff']) for r in checks))
if __name__=='__main__':compare();prior()
