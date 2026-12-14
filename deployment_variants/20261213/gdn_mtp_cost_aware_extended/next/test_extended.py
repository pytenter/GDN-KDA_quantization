"""CPU parity and causality checks on real, incomplete development receipts only."""
from pathlib import Path
import sys,torch,numpy as np,json
from fit_extended import grid,probe,cost,take
from utility_models import predict,train_policy,Model
from replay_checks import golden,check_cpu
from plan import write
from prepare import read
def load(d,M):
    by={}
    for g in ['speed8','speed32']:
        with np.load(d/'interim'/f'{g}.npz') as ar:
            by[g]={k:ar[k][:,:M] if k in ('x','y','n','t') else ar[k] for k in ('x','n','t','y','prefix','key','ctx')}
            by[g]['group']=np.repeat(g,len(ar['n']))
            by[g]['y']=by[g]['n'][:,-1:]>np.arange(1,M+1)
    return {k:np.concatenate([v[k] for v in by.values()]) for k in by[g]}
def test(d,old):
    torch.set_num_threads(1)
    for cap in [7,15]:
        dev=load(d,cap);loc=d/'ops'/f'test-code-{cap}'
        cfg=probe(d,old,cap,dev,loc)
        p=predict(dev['x'],cfg['models'])
        log={}
        for nm,cand in grid().items():
            if cand.cost in ('pieces','segments'):continue
            for group in cfg['groups']:
                tr=take(dev,dev['group']==group,p)
                cfg['groups'][group]['v2']=train_policy(cand,tr,cost(old,group,cap),446)
            js=json.loads(json.dumps(cfg))
            log[nm]=check_cpu(js,golden(js,dev))
            print(cap,nm,log[nm],flush=True)
        write(loc/'parity-dev.json',log)
        assert not any(v['errors'] for v in log.values())
if __name__=='__main__':test(*map(Path,sys.argv[1:]))
