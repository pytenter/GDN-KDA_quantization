"""Freeze one single-model-per-strategy portfolio after P2. No latent state simulation online."""
from packageR import *
import pandas as pd
from copy import deepcopy
def main(title,tag):
    folder=Path('fit')/title;stats=read(folder/'origin.json')
    plan={'v4draft':'A','v4history':'B','v4disagree':stats['D'],'v4residual':stats['F'],'v4regret':stats['selected']+'-multi-regret'}
    f=pd.read_csv(Path('report')/title/'T5.csv')
    bank={};prices=read(folder/'book.json')
    fee=read(Path('checks/priceS.json'))['fee']
    assert read(folder/'trained.json')['fee_override']==fee
    assert all(prices[g]['fee']==fee for g in DATASETS)
    # Single rule shared by all five to distinguish the effect of each feature family.
    z=f[f.model.isin(plan.values())].copy()
    z['relative']=z.groupby(['model','group']).tok_s.transform(lambda v:v/v.max())
    rule=z.groupby('rule').relative.mean().idxmax()
    for g in DATASETS:
        bank[g]={}
        for method,name in plan.items():
            model=read(folder/(name+'.json'))
            assert model['arch']=='multi' and model['features']==name.split('-')[0]
            bank[g][method]=entry(model,prices[g],rule,.8 if rule=='threshold' else 0.)
    ctrl=export(bank,tag,title,{g:list(bank[g]) for g in DATASETS})
    write(folder/'shortlist.json',dict(methods=plan,best_feedback=stats['selected'],regret_parent=next(k for k in plan if plan[k]==stats['selected']),rule=rule,source=file_hash(Path('fit')/(tag+'.json')),calibration=file_hash(Path('fit')/(title+'-table.json')),eval=file_hash(Path('report')/title/'T5.csv')))
    print(plan,rule,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
