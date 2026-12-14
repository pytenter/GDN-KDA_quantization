"""Independent policy traversal, paired diagnostics and decision audits. No test fitting."""
from pathlib import Path
from collections import Counter
import json,csv,sys,itertools,gzip
import numpy as np
from scipy.stats import spearmanr
from corpus import Data
from policy_early import GROUPS,curve,check_cost,tune_utility,walk,orientation
from fit_early import name,Linear
from prepare import read
from plan import write
from signals import vector

def table(path,rows):
    if not len(rows):return
    with (gzip.open(path,'wt',newline='') if str(path).endswith('.gz') else path.open('w',newline='')) as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def known_dp():
    # Two possible informative signals. At stage 0 pay to visit 1 or 2.
    leaf=np.array([[1.,-1.],[-1.,2.]])
    p=np.array([.4,.6])
    log=[]
    for tax in [0.,.1,.75,2.]:
        charge=[0,tax,tax*1.2]
        for bound in [1,2]:
            rewards=[leaf*.25,leaf*.8,leaf]
            values=[None]*3
            decisions=[None]*3
            for m in [2,1]:
                action=np.stack([*rewards[m].T,*[values[m+b]-charge[b] for b in range(1,min(bound,2-m)+1)]],1)
                values[m]=action.max(1)
                decisions[m]=action.argmax(1)
            step0=max([*(p@rewards[0]),*[p@values[b]-charge[b] for b in range(1,bound+1)]])
            paths=list(p@rewards[0])
            for b in range(1,bound+1):
                for rules in itertools.product(range(2+(b==1)),repeat=2):
                    branches=[rewards[b][i,r] if r<2 else leaf[i].max()-charge[1] for i,r in enumerate(rules)]
                    paths.append(float(p@branches)-charge[b])
            assert abs(max(paths)-step0)<1e-12
            log.append(dict(lookup_cost=tax,max_b=bound,backward=step0,enumeration=max(paths),policies=len(paths)))
    return log

def evaluate(old,dest):
    assert read(dest/'v1/verified.json')['pass_v1']
    d=Data(old,old.parent/'gdn_query_state_reader_20261213T0556Z',old.parent/'gdn_state_aware_mtp_20261213',True)
    cfg=read(old/'fit/decision.json')
    expected={a['prefix']:a['options']['utility'] for a in read(old/'analysis/actions.json')}
    results=[];errors=[];prediction=[];loss=[];per=[];pair=[]
    target=dest/'v1'
    table(target/'enumeration.csv',known_dp())
    for g in GROUPS:
        sel=(d.group==g)&(d.role=='test')
        z=cfg['groups'][g];over=cfg['overhead'][g];rho=z['rho']
        cost=np.asarray(z['cost']); split=over['split']
        n,t=d.c['n'][sel].mean(-1),d.c['t'][sel].mean(-1)
        obs=d.c['s'][sel]; keys=d.key[sel]; hashes=d.hash[sel]
        prob={m:Linear.restore(cfg['models'][str(m)]['model']).predict(vector(obs[:,:m],'F')) for m in range(1,7)}
        utility=n-rho*t
        mean_u=n-rho*cost
        pred_u={m:curve(prob[m])-rho*cost for m in prob}
        regions=np.arange(3,8)
        ii=np.arange(len(n))
        regress={}
        for m in prob:
            regress[m]={}
            for step,w in z['utility'][str(m)].items():
                x=vector(obs[:,:m],'F')
                v=Linear.design(x,np.asarray(w['mean']),np.asarray(w['std']))@np.asarray(w['w'])+w['b']
                regress[m][int(step)]=v[:,0]
        fee=lambda b:float(check_cost(over,[b])[0])
        def diag(variant):
            # Positive actions are locked terminal depths. Negative actions are additional observations.
            locked={};costs={};values={};actions={};counts={};decisions={};visits={};continuation={}
            for m in range(6,0,-1):
                kk=regions[regions>=m]; cols=kk-3
                if variant=='B': logits=mean_u
                elif variant in ('D','oracle_time_and_accept'): logits=utility
                elif variant=='oracle_time': logits=curve(prob[m])-rho*t
                else: logits=pred_u[m]
                greedy=kk[logits[:,cols].argmax(1)]
                bonus=logits[ii,greedy-3]
                allowed=sorted(regress[m])
                if variant=='E':allowed=[]
                if variant in ('F','G','H'):allowed=[b for b in allowed if b=='FGH'.index(variant)+1]
                truth={b:values[m+b]-rho*fee(b) for b in allowed}
                cont=truth if variant in ('C','D') else regress[m]
                choices=np.array([0]+allowed)
                y=np.stack([bonus,*[cont[b] for b in allowed]],1)
                chosen=choices[y.argmax(1)]
                action=np.where(chosen==0,greedy,-chosen)
                exitv=utility[ii,greedy-3]
                v=exitv.copy();k=greedy.copy();extra=np.zeros(len(n));checks=np.ones(len(n))
                for b in allowed:
                    take=chosen==b
                    v[take]=truth[b][take]
                    extra[take]=costs[m+b][take]+fee(b)
                    k[take]=locked[m+b][take]
                    checks[take]+=counts[m+b][take]
                if variant=='A':
                    best=np.max(np.stack([exitv,*truth.values()]),axis=0)
                    for b in allowed:
                        act=truth[b];est=cont[b];err=est-act
                        pick=chosen==b
                        yhat=est>bonus;optimal=act>exitv
                        reg=np.where(yhat, np.maximum(0.,exitv-act), np.maximum(0.,act-exitv))
                        errors.append(dict(group=g,m=m,b=b,N=len(n),mae=np.mean(abs(err)),rmse=np.mean(err**2)**.5,
                            r2=1-(err**2).mean()/np.var(act),spearman=spearmanr(est,act).statistic,
                            sign_accuracy=np.mean(yhat==optimal),stop_continue_regret_token=reg.mean(),
                            bias=err.mean(),selected_N=pick.sum(),selected_bias=err[pick].mean() if pick.any() else None,
                            realized_improvement=np.mean(act-exitv),selected_regret=(best-v).mean(),
                            max_prediction_optimism=(y.max(1)-v).mean()))
                        for i in ii:
                            prediction.append(dict(group=g,key=keys[i],prefix=hashes[i],m=m,b=b,pred=est[i],actual=act[i],
                                selected=int(pick[i]),stop_pred=bonus[i],stop_real=exitv[i],chosen=action[i]))
                    loss.append(dict(group=g,m=m,expected_commits_mae=np.abs(curve(prob[m])[:,cols]-n[:,cols]).mean(),
                        time_ms_mae=1000*np.abs(t[:,cols]-cost[cols]).mean(),
                        accept_brier=((np.minimum.accumulate(prob[m],axis=1)-d.c['y'][sel])**2).mean(),
                        time_opt_regret_token=(utility[:,cols].max(1)-exitv).mean(),
                        fitted_choice_regret_token=(best-v).mean(),select_optimism=(y.max(1)-v).mean()))
                locked[m]=k;counts[m]=checks;costs[m]=extra;values[m]=v;actions[m]=action
            k=locked[1]
            if variant=='A':
                assert all(expected[h]['k']==k[i] and expected[h]['checks']==counts[1][i] for i,h in enumerate(hashes))
                assert np.allclose([expected[h]['overhead_ms'] for h in hashes],(costs[1]+split+fee(1))*1e3)
            total=t[ii,k-3]+costs[1]+split+fee(1)
            committed=n[ii,k-3]
            assert np.allclose(values[1]-rho*(split+fee(1)),committed-rho*total)
            for i in ii:
                path=[];m=1
                while True:
                    a=actions[m][i];path.append(str(a))
                    if a>0:break
                    m-=a
                per.append(dict(group=g,method=variant,key=keys[i],prefix=hashes[i],chosen=k[i],checks=counts[1][i],actions=' '.join(path),
                                committed=committed[i],sec=total[i],over_ms=(costs[1][i]+split+fee(1))*1000))
            results.append(dict(group=g,method=variant,N=len(n),prompts=len(set(keys)),tok_s=committed.sum()/total.sum(),
                 k=k.mean(),checks=counts[1].mean(),committed=committed.mean(),average_cost_ms=total.mean()*1e3,
                 control_ms=(costs[1].mean()+split+fee(1))*1e3))
            return committed,total
        vals={v:diag(v) for v in [*'ABCDEFGH','oracle_time','oracle_time_and_accept']}
        a,b=vals['A']
        prompts,inverse=np.unique(keys,return_inverse=True)
        weights=np.random.default_rng(2261).multinomial(len(prompts),np.ones(len(prompts))/len(prompts),10000)
        sample=lambda x:weights@np.bincount(inverse,weights=x)
        base=sample(a)/sample(b)
        for v,(x,y) in vals.items():
            ci=np.quantile(100*(sample(x)/sample(y)/base-1),[.025,.975])
            pair.append(dict(group=g,vs_A=v,delta_pct=100*(x.sum()/y.sum()/(a.sum()/b.sum())-1),lo=ci[0],hi=ci[1]))
    for f,rows in [('upper_bounds',results),('value_errors',errors),('action_cost',loss),('continuation_points',prediction),
        ('variants',per),('variants_paired',pair)]:
        table(target/(f+'.csv'+('.gz' if len(rows)>7000 else '')),rows)
    print([(r['group'],r['method'],round(r['tok_s'],3)) for r in results])
if __name__=='__main__': evaluate(*map(Path,sys.argv[1:]))
