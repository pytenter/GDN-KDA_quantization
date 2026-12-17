import numpy as np, torch
from reference import decision,boundaries
def parity(config,features,ready,device):
    boundaries()
    rnd=np.random.default_rng(161209);checks=0; worst=0.;close=0;min_gap=1e9;errors=[]
    for i,row in enumerate(config['cpu_checks']):
        if i%8:continue
        g=row['group']
        for kind in ['recorded','extreme']:
            a=np.asarray(row['features'],dtype=np.float32)
            if kind=='extreme':
                a[:,0]=np.tile([1.,1e-12,0.5],5);a[:,6]=np.log(a[:,0]);a[:,4]=np.tile([0.,11.,.1],5)
            for (band,name,m),(graph,value,model) in ready.items():
                if band!=g:continue
                ref,gap,s,score=decision(config,g,name,m,a)
                min_gap=min(gap,min_gap)
                for fill in ['nan','random']:
                    x=a.copy();x[m:]=np.nan if fill=='nan' else rnd.normal(size=x[m:].shape)
                    features.copy_(torch.tensor(x[None],device=device))
                    eager=int(model.value().item())
                    if graph:graph.replay();got=int(value.item())
                    else:got=eager
                    if got!=eager or got!=ref:
                        errors.append([i,kind,name,m,int(ref),eager,got,float(gap)])
                    checks+=1
    return dict(device=str(device),comparisons=checks,min_margin=float(min_gap),errors=errors,pass_all=not errors)
if __name__=='__main__':
    import json,os,sys
    from pathlib import Path
    r=Path(os.environ['R']);sys.path.insert(0,str(r/'src'))
    from live import Live
    from decide3 import Online
    config=json.loads((r/'config.json').read_text())
    features=torch.zeros(1,15,8);rules={}
    for g in config['groups']:
        for name in config['methods'][g]:
            if name.startswith('fixed'):continue
            for m in config['live'][g].get(name,{}).get('schedule',range(1,15)):
                rules[g,name,m]=(None,None,(Online if name in config['v3'][g] else Live)(config,g,name,m,features,torch.zeros(())))
    q=parity(config,features,rules,'cpu');print(str(q)[:420])
    (r/'cpu.json').write_text(json.dumps(q));assert q['pass_all']
