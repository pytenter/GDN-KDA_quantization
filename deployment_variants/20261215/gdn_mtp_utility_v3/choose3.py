"""Freeze an offline shortlist. No dev or independent online outputs read here."""
from sweep3 import *
from decide3 import Online
from dispatch3 import OnlineRule,reachable
from prepare import file_hash
from collections import defaultdict
import csv
def ranking(g):
    rates=defaultdict(list)
    for i in range(4):
        for r in csv.DictReader(open(f'analysis/sweep-{g}-{i}.csv')):
            rates[(r['model'],r['kind'],int(r['set']))].append((int(r['tokens']),float(r['seconds'])))
    assert len(rates)==72 and all(len(z)==4 for z in rates.values())
    return sorted([(sum(a for a,b in z)/sum(b for a,b in z),k) for k,z in rates.items()],reverse=True)
def choices(g):
    order=ranking(g)
    # Adaptive paired advantage, shrinkage, conservative gain and conditional survival.
    rows=[]
    for f in (lambda x:x[1]=='D3',lambda x:x[1]=='D2',lambda x:x[0].startswith('hazard') and x[1] in ('D2','D3','D4'),lambda x:x[1]=='D4',lambda x:x[1] in ('B','C')):
        k=next(k for _,k in order if f(k))
        if k not in rows:rows.append(k)
    return rows
def build(ds,g,candidates):
    mask=ds['group']==g
    price=prices(ds,g,mask)
    bank={}
    for i,(name,kind,S) in enumerate(candidates):
        d=take(ds,load(name,4),mask)
        bank[f'pick{i}']=fit(d,price,name,kind,SETS[S-1])
    return bank
def finish(cfg,ds,path):
    cfg['cpu_checks']=[]
    for g in GROUPS:
        gg=cfg['groups'][g]
        specs=cfg['v3'][g]
        gg['starts']={k:v.get('first',1) for k,v in specs.items()}
        for a in specs.values():
            n=a['model']
            if n not in cfg['predictors']:cfg['predictors'][n]=read(Path('fit')/n/'model.json')
        ids=np.flatnonzero(ds['group']==g)
        for idx in ids[::max(1,len(ids)//6)][:6]:
            f=tensor(ds['x'][idx:idx+1]);ctx=tensor(ds['ctx'][idx])
            row=dict(group=g,ctx=float(ctx),features=f[0].tolist(),prefix=str(ds['prefix'][idx]),rules={})
            for method in [*specs,'a1','a2','v2','svip-opt','dloop','dloop-full']:
                ms=reachable(gg,method,15)
                if method in specs:
                    a=specs[method]
                    if a.get('restrict') in ('period','static'):ms=a['schedule']
                    if a.get('restrict')=='single':ms=[a['first']]
                acts=[]
                for m in ms:
                    rule=(Online if method in specs else OnlineRule)(cfg,g,method,m,f,ctx)
                    act=int(rule.value());assert m<=act<=15 or (act<0 and m-act<15)
                    acts.append([m,act])
                row['rules'][method]=acts
            cfg['cpu_checks'].append(row)
    if path.exists():assert read(path)==cfg
    else:write(path,cfg)
    print(path,file_hash(path))
def run_dev():
    torch.set_num_threads(1)
    ds=data();cfg=read(Path('old/fit/k15/controller.json'))
    cfg.update(v3={},predictors={},methods={},kmin=dict(a1=2,a2=1,v2=3),shortlist={},stage='screen')
    for g in GROUPS:
        picks=choices(g);cfg['shortlist'][g]=[list(x) for x in picks]
        print(g,picks)
        cfg['v3'][g]=build(ds,g,picks)
        z=cfg['groups'][g]
        p1=read(Path('fit/p1.json'))[g]
        z.update(a1=p1['a2'],a2=p1['a1'])
        cfg['methods'][g]=list(dict.fromkeys(['v2','a1','a2','fixed5','fixed6','fixed'+str(z['best_k']),*cfg['v3'][g]]))
    finish(cfg,ds,Path('fit/dev-controller.json'))
if __name__=='__main__':run_dev()
