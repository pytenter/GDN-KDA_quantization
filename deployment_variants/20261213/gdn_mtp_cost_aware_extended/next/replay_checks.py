"""Generate golden actions on dev only; check GPU implementation independently."""
import numpy as np
import torch,json
from utility_models import evaluate,Model,predict
from baseline_rules import act
from extended_cuda import OnlineRule
from prepare import read
from plan import write

def golden(cfg,ds,n=20):
    checks=[]
    for g,gp in cfg['groups'].items():
        use=np.flatnonzero(ds['group']==g)
        ix=use[np.linspace(0,len(use)-1,min(n,len(use)),dtype=int)]
        va={k:v[ix] for k,v in ds.items()}
        va['p']=predict(va['x'],cfg['models'])
        actions={}
        for kind in ('svip-opt','single','interval','uncertain','dloop','dloop-full','utility','v2'):
            if kind in ('utility','v2'):
                params=gp[kind];model=Model(**params['model'])
                a=evaluate(model,va,params,train=False,heads={int(k):v for k,v in params['heads'].items()})
            else:a=act(gp.get(kind,kind) if kind in ('single','interval') else kind,va,gp['utility'])
            actions[kind]=a['path']
        for i,idx in enumerate(ix):
            trace={}
            for name,y in actions.items():
                trace[name]=[[m,int(v)] for m,v in enumerate(y[i]) if v]
            checks.append(dict(group=g,prefix=str(ds['prefix'][idx]),ctx=int(va['ctx'][i]),features=va['x'][i].tolist(),rules=trace))
    return checks

def check_cpu(cfg,checks):
    cnt=0;off=[]
    unit={}
    data=torch.zeros((1,cfg['cap'],8))
    ctx=torch.zeros(())
    for record in checks:
        ctx.fill_(record['ctx'])
        data.copy_(torch.tensor([record['features']]))
        g=record['group']
        for method,dec in record['rules'].items():
            for m,value in dec:
                key=(g,method,m)
                if key not in unit:unit[key]=OnlineRule(cfg,g,method,m,data,ctx)
                got=int(unit[key].value().item())
                cnt+=1
                if got!=value:off.append((record['prefix'],g,method,m,got,value))
    return dict(checked=cnt,errors=off)
def seal(cfg,ds,out):
    cfg=json.loads(json.dumps(cfg,allow_nan=False))
    cfg['cpu_checks']=golden(cfg,ds)
    summary=check_cpu(cfg,cfg['cpu_checks'])
    write(out.with_suffix('.parity.json'),summary)
    assert not summary['errors'],summary
    write(out,cfg)
