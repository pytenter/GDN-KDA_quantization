from interval3 import *
from scores3 import prices
from predict3 import GROUPS,data
from scan_analysis import csvout
from plan import write
from prepare import read
from pathlib import Path
import json, sys
def load(name,fold):
    with np.load(f'fit/{name}/o{fold}.npz') as z:return z['p']
def run(g,fold):
    torch.set_num_threads(1)
    out=Path('analysis')/f'sweep-{g}-{fold}.csv'
    if out.exists():return
    ds=data();cv=folds(ds['key']); tr=(ds['group']==g)&(cv!=fold);te=(ds['group']==g)&(cv==fold)
    assert not set(ds['key'][tr])&set(ds['key'][te])
    book=prices(ds,g,tr); table=[];gain=[]
    for name in read(Path('fit/selection1.json'))[g]:
        p=load(name,fold); train=take(ds,p,tr); test=take(ds,p,te)
        for kind in ['B','C','D1','D2','D3','D4']:
            for j,steps in enumerate(SETS):
                ctrl=fit(train,book,name,kind,steps)
                result=estimate(test,ctrl,collect=True)
                tag=dict(group=g,fold=fold,model=name,kind=kind,set=j+1)
                table.append(dict(**tag,**summary(result)))
                gain.extend(dict(**tag,**r) for r in result['events'])
        print(g,fold,name,'completed',flush=True)
    csvout(out.with_suffix('.voi.csv'),gain);csvout(out,table)
if __name__=='__main__':run(GROUPS[int(sys.argv[1])//4],int(sys.argv[1])%4)
