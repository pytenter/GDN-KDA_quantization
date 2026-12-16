from base import *
torch=legacy()
import scan_analysis,utility_models,graph_costs,refit3,predict3,decide3
from prepare import ids_hash
def load():
    ds=arrays(U/'analysis/dev.npz')
    assert sha(U/'analysis/dev.npz')==read(U/'analysis/prior.done')['sha']
    d,exc,checked=scan_analysis.read_run(E)
    assert checked==read(U/'analysis/prior.done')['check']
    assert sorted(d)==list(ds['prefix']) and len(exc)==40
    for i,h in enumerate(ds['prefix']):
        a=d[h]
        assert np.array_equal(a['x'].astype('f'),ds['x'][i]) and np.array_equal(a['n'],ds['n'][i])
        assert np.allclose(a['t'].mean(1),ds['t'][i],atol=1e-12,rtol=0)
    plans={c['key']:c for c in read(E/'plan.json')}
    assert len({c['prompt_id'] for c in plans.values()})==len(plans)==128
    cv=utility_models.folds(ds['key']); mapper=dict(zip(ds['key'],cv))
    assert len(mapper)==128
    out=[]; raw=[]
    def add(panel,key,prefix,ctx,x,n,t,reason='',rep=1):
        p=plans[key]
        assert len(t)==len(n)==len(x)==15 and np.isfinite(t).all() and min(t)>0
        L=int(n[-1])-1 if not reason else -1
        if not reason:assert np.array_equal(n,1+np.minimum(np.arange(1,16),L))
        out.append(dict(panel=panel,key=key,prompt_id=p['prompt_id'],input_hash=p['input_sha256'],group=p['group'],prefix=prefix,ctx=ctx,x=x,n=np.array(n,int),t=t,L=L,reason=reason,fold=mapper[key],reps=rep))
    drops={a['prefix']:a for a in exc}
    for key,p in plans.items():
        for fr in read(E/'prefixes'/(key+'.json')):
            h=fr['hash'];z=sorted(fr['rows'],key=lambda v:(v['k'],v['repeat']))
            times=np.array([a['wall_ns']*1e-9 for a in z]).reshape(15,3)
            assert len({tuple(a['raw_output']) for a in z})>=1 and all(a['raw_output']==z[3*(a['k']-1)]['raw_output'] for a in z)
            reason='' if h in d else '+'.join(k for k,v in drops[h].items() if v is True)
            n=[len(a['raw_output']) for a in z[::3]]
            add('V3',key,h,p['prompt_tokens']+fr['position']-1,fr['metrics'],n,times.mean(1),reason,3)
            raw.extend([dict(panel='V3',prefix=h,k=v['k'],repeat=v['repeat'],N=len(v['raw_output']),raw_N=len(v['raw_output']),wall_ns=v['wall_ns'],gpu_ms=v['gpu_ms'],reason=reason) for v in z])
    v=arrays(R/'analysis/focus.npz')
    sel=arrays(R/'analysis/selection.npz')
    for k in ('key','prefix','timed','rawN','rawT','X'): assert np.array_equal(v[k],sel[k])
    orig={h:i for i,h in enumerate(v['prefix']) if v['timed'][i]}
    exclude={a['prefix']:a['reason'] for a in rows(R/'analysis/focus-excluded.csv')}
    meta=read(R/'panel/metadata.json'); tokens=read(R/'panel/input-tokens.json')
    found=set();reasons=Counter()
    for key,s in read(R/'analysis/focus-paths.json').items():
        f=J/s; req=read(f.parent.parent/'requests'/f.name)
        assert sha(f)==req['rounds_sha256'] and req['key']==key
        assert plans[key]['input_sha256']==meta[key]['sha']==req['input_sha256'] and plans[key]['prompt_id']==meta[key]['id']
        for turn in read(f):
            y=turn.get('label',{});z=sorted(y.get('timed',[]),key=lambda v:v['k'])
            if not z:continue
            assert [a['k'] for a in z]==list(range(1,16))
            assert all(a['graph_width']==a['k']+1 for a in z)
            h=y['prefix_sha'];reason=exclude.get(h,'')
            assert h==ids_hash(tokens[key]['input_ids']+req['ids'][:turn['before']])
            n=[position(a['raw_output'],len(a['raw_output'])) for a in z]
            t=np.array([a['wall_ns']*1.e-9 for a in z])
            x=xy(np.array([y['x']],dtype='f'))[0]
            if not reason:
                i=orig[h];found.add(h)
                assert np.array_equal(v['rawT'][i],t) and np.array_equal(v['rawN'][i],n)
                assert v['ctx'][i]==turn['pos'] and np.array_equal(x,xy(v['X'][i:i+1])[0])
                assert all(a['raw_output']==y['raw'][:a['k']+1] and a['candidates'][1:]==y['candidates'][:a['k']] for a in z)
            reasons[reason]+=1
            add('V4',key,h,turn['pos'],x,n,t,reason)
            raw.extend([dict(panel='V4',prefix=h,k=a['k'],repeat=0,N=n[b],raw_N=len(a['raw_output']),wall_ns=a['wall_ns'],gpu_ms=a['gpu_ms'],reason=reason) for b,a in enumerate(z)])
    assert found==set(orig) and len(found)==727
    a={k:np.array([r[k] for r in out]) for k in out[0]}
    a['x']=a['x'].astype('f')
    assert len(out)==len(set(zip(a['panel'],a['prefix'])))
    overlaps=[]
    for g in G:
        mask=(a['group']==g)&(a['L']>=0)
        i=mask&(a['panel']=='V3');j=mask&(a['panel']=='V4')
        stats=dict(group=g)
        for k in ['prompt_id','prefix']:
            l=set(a[k][i]);r=set(a[k][j]);stats.update({k+'_v3':len(l),k+'_v4':len(r),k+'_both':len(l&r)})
        overlaps.append(stats)
    write(O/'overlap.csv',overlaps)
    write(Z/'raw-clocks.csv.gz',raw)
    write(Z/'prefix-keys.csv',[{k:v for k,v in r.items() if k not in ('x','n','t')} for r in out])
    np.savez_compressed(Z/'panel.npz',**a)
    print('archived',checked,reasons,overlaps,flush=True)
    return ds,cv,a
def build(ds,cv,a):
    p=np.zeros((len(a['n']),14,15),'f')
    rawchecks=[];pricebook=[];sources=[]
    extra=a['L']<0
    for g in G:
        name,kind,S=cfg['chosen'][g]['definition']
        family=name.split('-')[1]
        book=graph_costs.prices(clock(g))
        for f in range(4):
            tr=cv!=f; incl=tr&(ds['group']==g);test=(a['group']==g)&(a['fold']==f)
            assert not set(ds['key'][tr])&set(a['key'][test])
            cost=ds['t'][incl];rho=(ds['n'][incl].sum(0)/cost.sum(0)).max()
            choices=dict(rho=float(rho),cost=cost.mean(0).tolist(),fee=book['fees'],delta=book['delta'])
            prob=arrays(U/'fit'/name/f'o{f}.npz')['p']
            train=refit3.take(ds,prob,incl)
            s=refit3.fit(train,choices,name,kind,refit3.SETS[S-1])
            dump(Z/f'cache/{g}-{f}.json',s)
            strict=test&(a['panel']=='V3')&~extra
            loc=np.searchsorted(ds['prefix'],a['prefix'][strict])
            assert np.array_equal(ds['prefix'][loc],a['prefix'][strict])
            p[strict]=prob[loc]
            # Same logit model, outer train fold, as baseCVR.py. Never refit on any V4 labels.
            ft=lambda x,m:predict3.features(predict3.tensor(x[:,:m]),None,family,None)
            assert name in ['logit-F1','logit-F12']
            hds={};err=[]
            for m in range(1,15):
                h=predict3.trained(ft(ds['x'][tr],m),predict3.tensor(ds['y'][tr]),'logit',446,predict3.tensor(ds['t'][tr].mean(0)))
                hds[m]=h
                r=predict3.survival(predict3.apply(predict3.bind(h,'cpu'),ft(a['x'][test],m)),'logit').numpy()
                err.extend(np.abs(r[strict[test]]-p[strict,m-1]).flatten())
                p[test&~strict,m-1]=r[~strict[test]]
            dump(Z/f'cache/{g}-{f}-logit.json',hds)
            rawchecks.append(dict(group=g,fold=f,model=name,max_abs=float(max(err)),mean_abs=float(np.mean(err)),train_prompts=len(set(ds['key'][tr])),eval_prompts=len(set(a['key'][test])),overlap=0))
            print(g,f,'logit max abs',max(err),flush=True)
            # Quantiles of causal raw observable signals, per held-out depth, labels never consulted.
            from policy import signals
            q=np.quantile(signals(ds['x'][incl]),.95,axis=0)
            np.save(Z/f'cache/{g}-{f}-trigger.npy',q)
            for m in range(1,15):
                c=[x for x in clock(g)['checks'] if x['b']==m and x['method']=='utility']
                pricebook.append(dict(group=g,fold=f,m=m,rho_train=rho,fee_us=s['fee'][m]*1e6,readback_us=1e6*mean_median(c,'readback_s'),feature_gpu_us=1000*mean_median(c,'feature_ms'),prediction_gpu_us=1000*mean_median(c,'predict_ms'),samples=len(c)))
    assert np.isfinite(p).all() and not (p[:,0,0]==0).any()
    write(O/'predictor_check.csv',rawchecks);write(O/'costs.csv',pricebook)
    np.save(Z/'survival.npy',p)
def mean_median(c,k):return np.median([v[k] for v in c])
if __name__=='__main__':build(*load())
