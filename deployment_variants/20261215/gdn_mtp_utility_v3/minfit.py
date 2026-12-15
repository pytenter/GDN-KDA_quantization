import sys,numpy as np,json,copy,torch
from pathlib import Path
from prepare import read,file_hash
from plan import write
from fit_extended import take,grid,hardware
from utility_models import folds
from minimum import Model,evaluate,train_policy,stats
from predict3 import GROUPS,data
from scan_analysis import csvout
torch.set_num_threads(1)
old=Path('old')
ds=data(); s=old/'fit/k15'; cfg=read(s/'controller.json'); cv=folds(ds['key'])
log=[];items=[];pol={}
for outer in range(5):
    src=next((s/'oof').glob(f'K15-446-o{outer}-*.npz'))
    with np.load(src) as z:pred={int(k):z[k] for k in z.files}
    for g in GROUPS:
        common=ds['group']==g
        tr=take(ds,common&(cv!=outer),pred)
        va=take(ds,common&(cv==outer),pred)
        hw=hardware(old,g,15)
        if outer==4:pol[g]={}
        info=cfg['groups'][g]
        for low in (3,2,1):
            model=Model(**vars(grid()[info['winner']]),kmin=low)
            ctrl=train_policy(model,tr,hw['fees'],446,segments=hw)
            if outer==4:
                pol[g]['v2' if low==3 else f'a{low}']=ctrl
                continue
            a=evaluate(model,va,ctrl,train=False,heads=ctrl['heads'])
            log.append(dict(group=g,fold=outer,kmin=low,**stats(a,va)))
            for j,k in enumerate(a['k']):
                items.append(dict(group=g,key=va['key'][j],prefix=va['prefix'][j],fold=outer,kmin=low,k=k,first_p=va['x'][j,0,0],checks=int((a['path'][j]!=0).sum()),N=va['n'][j,k-1],seconds=va['t'][j,k-1]+a['charge'][j],cost=a['charge'][j]))
        print(outer,g,'ok',flush=True)
csvout(Path('analysis/minimum-fold.csv'),log)
csvout(Path('analysis/minimum-prefix.csv'),items)
write(Path('fit/p1.json'),pol)
