"""Re-estimate V3 and static predictors on strictly separate original-prompt folds."""
import numpy as np
from pathlib import Path
import torch
from prepare import *
import predict3 as model
import refit3 as refit
from utility_models import folds
from baseline_rules import act
from graph_costs import prices
from scan_analysis import csvout
from plan import write
from jointR import panel_folds
def rebase(d):
    old=dict(np.load('v3/analysis/dev.npz'));original=folds(old['key']);frozen=read(Path('v3/fit/final-controller.json'))
    idx={k:i for k,i in zip(old['key'],original)}
    fold=np.asarray([idx[k] for k in d['key']])
    x=np.zeros((len(fold),15,8),dtype='f');x[:,:,[0,1,3,4,6,2]]=d['X']
    ans={};records=[]
    for g in DATASETS:
        name,kind,space=frozen['chosen'][g]['definition']
        family=name.split('-')[1];price=prices(read(Path('v3/results/cost1/costs')/(g+'.json')))
        for hold in range(4):
            include=(original!=hold)&(old['group']==g);use=(fold==hold)&(d['group']==g)&d['timed']
            if not use.any():continue
            prompt=set(old['key'][include])
            assert not prompt&set(d['key'][use])
            prob=np.load(Path('v3/fit')/name/f'o{hold}.npz')['p']
            training=refit.take(old,prob,include)
            clock=old['t'][include];rho=float(np.max(old['n'][include].sum(0)/clock.sum(0)))
            base=dict(cost=clock.mean(0).tolist(),fee=price['fees'],delta=price['delta'],rho=rho)
            policy=refit.fit(training,base,name,kind,refit.SETS[space-1])
            tr=original!=hold
            p=np.zeros((len(x),14,15),dtype='f')
            for m in range(1,15):
                # No context terms used by the two V3 winners.
                ft=lambda a:model.features(model.tensor(a[:,:m]),None,family,None)
                h=model.trained(ft(old['x'][tr]),model.tensor(old['y'][tr]),'logit',446,model.tensor(old['t'][tr].mean(0)))
                p[use,m-1]=model.survival(model.apply(model.bind(h,'cpu'),ft(x[use])),'logit').numpy()
            test=refit.take(dict(n=d['rawN'],t=d['rawT'],key=d['key']),p,use)
            sched=frozen['chosen'][g]['controls']['static']
            static=dict(policy,restrict='static',schedule=refit.SCHEDULES[int(sched[-1])])
            for each,ctrl in [('V3',policy),('static',static)]:
                out=refit.estimate(test,ctrl)
                for j,i in enumerate(np.flatnonzero(use)):
                    records.append(dict(prefix=d['prefix'][i],group=g,method=each,k=int(out['k'][j]),charge=float(out['fee'][j]),fold=hold))
            # Fit scalar gate thresholds on the training fold only.
            data=dict(n=old['n'][include],x=old['x'][include],p=None)
            cfg=dict(fee=base['fee'],rho=rho,price={'mean':base['cost']},split=frozen['groups'][g]['utility'].get('split',0.))
            ab=np.polyfit(np.arange(2,15),clock.mean(0)[2:],1)
            cfg['hibana_slope']=max(0.,float(ab[0]/max(.001,ab[1])))
            for each,param in [('svip-opt','svip_h'),('dloop-full','full_gate'),('dloop','dloop')]:
                reference=data['x']
                if each=='svip-opt':samples=np.sqrt(np.maximum(0,reference[:,2:14,4]))
                else:samples=np.concatenate([reference[:,j:j+3,6].sum(1) for j in range(0,12 if each=='dloop-full' else 3,3)])
                pts=[]
                for th in np.unique(np.quantile(samples,np.linspace(0,1,45))):
                    cfg[param]=th;out=act(each,data,cfg)
                    ii=np.arange(len(clock)),out['k']-1
                    pts.append((data['n'][ii].sum()/(clock[ii]+out['charge']).sum(),th))
                cfg[param]=max(pts)[1]
            for each in ('hibana','svip-opt','dloop','dloop-full'):
                out=act(each,dict(x=x[use],n=d['rawN'][use],p=None,q=d['q'][use]),cfg)
                for j,i in enumerate(np.flatnonzero(use)):
                    records.append(dict(prefix=d['prefix'][i],group=g,method=each,k=int(out['k'][j]),charge=float(out['charge'][j]),fold=hold))
            print('controls',g,hold,int(use.sum()),flush=True)
    csvout(Path('analysis')/(sys.argv[1]+'-controls.csv'),records)
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    rebase(dict(np.load('analysis/'+sys.argv[1]+'.npz')))
