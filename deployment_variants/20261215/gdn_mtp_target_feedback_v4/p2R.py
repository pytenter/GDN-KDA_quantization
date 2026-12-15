"""Screen incremental information without test outcomes. Lower scores are improvements."""
from jointR import *
from plan import write
from scan_analysis import csvout
from trainR import SCREEN
import pandas as pd,sys
def stats(p,L):
    s=p[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1];m=np.arange(14)
    y=L[:,None,None]>np.arange(15)
    err=L[:,None]<=m
    a=1-s[:,m,m]
    ce=-np.log(p[np.arange(len(p)),:,L].clip(1e-10)).mean(1)
    return np.stack([ce,((s-y)**2).mean((1,2)),((a-err)**2).mean(1),np.abs(s.sum(2)-L[:,None]).mean(1)],1)
def test(title):
    folder=Path('fit')/title
    d=dict(np.load('analysis/'+title+'.npz'))
    fold=panel_folds(d)
    measures={k:stats(np.load(folder/(k+'.npz'))['p'],d['L']) for k in SCREEN}
    table=[];stats_rows=[]
    criteria=['nll','brier','error_brier','mae']
    choices=[]
    for g in DATASETS:
        cut=d['group']==g
        ids,ix=np.unique(d['key'][cut],return_inverse=True)
        w=np.random.default_rng(446).multinomial(len(ids),np.ones(len(ids))/len(ids),size=10000)
        for name,x in measures.items():
            p=np.stack([x[cut][ix==j].mean(0) for j in range(len(ids))])
            stats_rows.append(dict(group=g,model=name,prompts=len(p),samples=len(ix),**dict(zip(criteria,p.mean(0)))))
            for base in ['A','B','shuffle','cross','constant','width']:
                if base==name:continue
                delta=x[cut]-measures[base][cut]
                v=np.stack([delta[ix==j].mean(0) for j in range(len(ids))])
                bounds=np.percentile((w@v)/len(ids),[2.5,97.5],axis=0)
                for j,metric in enumerate(criteria):
                    table.append(dict(group=g,model=name,base=base,prompts=len(ids),metric=metric,delta=v[:,j].mean(),lo=bounds[0,j],hi=bounds[1,j],wins=(v[:,j]<0).sum(),prefix_weighted_delta=delta[:,j].mean()))
    df=pd.DataFrame(table);df.to_csv('analysis/'+title+'-M6.csv',index=False)
    scores=pd.DataFrame(stats_rows);scores.to_csv('analysis/'+title+'-screen.csv',index=False)
    for key in ['D','F','H','G','compactR','compactD','compactL','lean','match','cal']:
        frame=df[(df.model==key)&(df.metric=='brier')&df.base.isin(['A','B'])]
        if (frame.delta<0).all() and (frame[frame.base=='B'].hi<0).all():choices.append(key)
    gate=dict(training=title,models=SCREEN,paired_prompts={g:len(set(d['key'][d['group']==g])) for g in DATASETS},stable=choices,expand=bool(choices),
       criterion='predeclared exploratory trigger only: lower per-prompt RPS/15 than A and B at both lengths, upper 95% cluster bound below zero vs B at both. Not a significance claim after model search.',
       unmatched_cross=int((np.load(folder/'permutations.npz')['cross']<0).sum()))
    write(folder/'signal.json',gate)
    print(gate,flush=True)
    print(scores[scores.model.isin(list('ABDFGH')+['compactD','compactR','shuffle'])].round(5).to_string(index=False),flush=True)
if __name__=='__main__':test(sys.argv[1])

