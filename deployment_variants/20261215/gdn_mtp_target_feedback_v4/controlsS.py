"""Independent offline controls for the feature family promoted on development.
No changes to deployed predictors or test eligibility. Only original training folds.
"""
from pathlib import Path
from trainS import train
from evalS import evaluate
from prepare import read,file_hash
from plan import write
import os,shutil,numpy as np,pandas as pd,torch
torch.set_num_threads(1)
os.environ['TRAIN_JOBS']='1'
target='selected-controls'
origin=Path('fit/selection');folder=Path('fit')/target
folder.mkdir(exist_ok=True,parents=True)
selected=read(Path('fit/freeze.json'))['best_feature']
if selected not in ('F','compactD'):raise ValueError(selected)
def clone(x,y):
    if not y.exists():shutil.copy2(x,y)
    assert file_hash(x)==file_hash(y)
for x in [Path('analysis/selection.npz'),Path('analysis/selection-controls.csv'),*sorted(Path('fit').glob('selection-history*.npz'))]:
    clone(x,x.with_name(x.name.replace('selection',target,1)))
clone(origin/'shuffled.npz',folder/'shuffled.npz')
write(folder/'origin.json',read(origin/'origin.json'))
write(folder/'matched-parent.json',selected)
if not (folder/'trained.json').exists():
    train(target,['permuted','matched','swap'])
evaluate(target)
for key in ['prefix','key','fold','T','TM','rate','N']:
    assert np.array_equal(np.load(folder/'eval.npz')[key],np.load(origin/'eval.npz')[key])
d=np.load('analysis/selection.npz')
keys=d['key'];g=d['group'];L=d['L']
rng=np.random.default_rng(446)
def loss(name):
    root=origin if name in [selected,'B'] else folder
    p=np.load(root/(name+'.npz'))['p']
    s=p[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1]
    return np.square(s-(np.arange(15)[None,None,:]<L[:,None,None])).mean((1,2))
def width(x):return len(read(x)['mu'])
h=width(origin/(selected+'.json'))
out=[]
for name in ['matched','permuted','swap','B']:
    if name!='B':assert width(folder/(name+'.json'))==h
    delta=loss(selected)-loss(name)
    for a in ['speed8','speed32']:
        group=sorted(set(keys[g==a]))
        y=np.array([delta[keys==key].mean() for key in group])
        lo,hi=np.quantile(y[rng.integers(len(y),size=(10000,len(y)))].mean(1),[.025,.975])
        out.append(dict(group=a,model=selected,parameters=16*(h+1),base=name,metric='brier',n=len(y),delta=y.mean(),lo=lo,hi=hi,wins=(y<0).sum()))
p=Path('report/selection')
pd.DataFrame(out).to_csv(p/'M6-promoted.csv',index=False)
def merged(name):
    x=pd.read_csv(p/name)
    a=x[x.model.isin([*list('ABCDEFGH'),selected,selected+'-multi-regret'])]
    b=pd.read_csv(Path('report')/target/name)
    z=pd.concat([a,b],ignore_index=True)
    z['feature_family']=selected
    z['case']=z.model.replace({selected:'best',selected+'-multi-regret':'I','permuted':'J','matched':'K','swap':'J-across'})
    z.to_csv(p/(name[:-4]+'-promoted.csv'),index=False)
for n in ('T2.csv','T5.csv','T7.csv'):merged(n)
print(pd.DataFrame(out).round(5).to_string(index=False))

