"""P4 cross-fitted evaluation, keeping the forecast and cost book fixed per contender.
All admission and selection data here are development-only.
"""
from choose3 import *
from refit3 import fit
from copy import deepcopy
from interval3 import SCHEDULES
def control(spec,name,extra=None):
    a=deepcopy(spec)
    if name=='adaptive':return a
    if name in ('matched','uncertainty'):return deepcopy(extra[name])
    if name=='forced':
        a.update(restrict='one')
        if 'map' in a:
            a['map']={m:[(-1 if x<0 else 0) for x in values] for m,values in a['map'].items()}
        return a
    if name=='noearly':
        a.update(restrict='noearly',schedule=list(range(1,15)))
        return a
    if name.startswith('once'):
        a.update(restrict='single',first=int(name[4:]))
        return a
    assert name.startswith('sched')
    j=int(name[5:]);s=SCHEDULES[j]
    a.update(restrict='period' if j<4 else 'static',first=s[0],schedule=s)
    return a
def siblings(tr,book,a):
    return {name:fit(tr,book,a['model'],kind,a['steps']) for name,kind in [('uncertainty','B'),('matched','V2matched')]}
all_names=['once1','once2','once3']+[f'sched{i}' for i in range(7)]+['uncertainty','matched','adaptive','forced','noearly']
def matched_variants(d,price,model,kind,steps):
    a=fit(d,price,model,kind,steps)
    extra=siblings(d,price,a)
    return {n:control(a,n,extra) for n in all_names}
def rate(z):return float(z['N'].sum()/z['sec'].sum())
def jobs(idx):
    torch.set_num_threads(1)
    g=GROUPS[idx//4];fold=idx%4
    path=Path('analysis')/f'ablation-{g}-{fold}.csv'
    if path.exists():return
    ds=data();cv=folds(ds['key']);tr=(ds['group']==g)&(cv!=fold);te=(ds['group']==g)&(cv==fold)
    assert not set(ds['key'][tr])&set(ds['key'][te])
    price=prices(ds,g,tr);table=[];sensitivity=[];pairs=[];cache={}
    for n,(model,kind,S) in enumerate(choices(g)):
        p=load(model,fold);d=take(ds,p,tr);t=take(ds,p,te)
        steps=SETS[S-1];uid=f'pick{n}'
        base=dict(group=g,fold=fold,candidate=uid,model=model,kind=kind,set=S)
        # A uses one fit and alters action masks. B independently calibrates
        # each rule by a three-point rho grid with the same train-only OOF data.
        # The underlying hardware model, legal range and forecasts are unchanged.
        bank={}
        for mult in (1.,.95,1.05):
            book={**price,'rho':price['rho']*mult}
            bank[mult]=matched_variants(d,book,model,kind,steps)
            bank[mult]['forced-refit']=fit(d,book,model,kind,[1])
        for name in all_names:
            for run in ['shared','refit']:
                key='forced-refit' if run=='refit' and name=='forced' else name
                mult=1. if run=='shared' else max(bank,key=lambda v:rate(estimate(d,bank[v][key])))
                spec=bank[mult][key]
                z=estimate(t,spec)
                table.append(dict(**base,method=name,mode=run,rho_factor=mult,**summary(z)))
                if run!='shared':continue
                steps_paid=z['path']!=0
                count=steps_paid.sum(1)
                charge=tensor(spec['fee'])
                paid=charge[spec.get('first',1)]+charge[(-z['path']).clamp_min(0)].sum(1)
                clean=z['sec']-paid
                for us in [0,10,25,50,75,100,150,200,300,500,1000]:
                    sensitivity.append(dict(**base,method=name,us=us,N=int(z['N'].sum()),seconds=float((clean+count*us*1e-6).double().sum()),checks=int(count.sum()),prefixes=len(count)))
                if name in ['adaptive','forced','noearly','once1'] or name.startswith('sched'):
                    for j,src in enumerate(np.flatnonzero(te)):
                        pairs.append(dict(**base,method=name,prefix=ds['prefix'][src],key=ds['key'][src],N=int(z['N'][j]),sec=float(z['sec'][j]),k=int(z['k'][j]),checks=int(count[j]),actions=' '.join(str(int(i)) for i in z['path'][j] if i)))
        print(g,fold,uid,model,kind,flush=True)
    import gzip
    with gzip.open(path.with_suffix('.pairs.csv.gz'),'wt') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    csvout(path.with_suffix('.price.csv'),sensitivity);csvout(path,table)
if __name__=='__main__':jobs(int(sys.argv[1]))
