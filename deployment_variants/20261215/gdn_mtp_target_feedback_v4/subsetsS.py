"""Additional held-out comparisons. Does not change online gates or the test set."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

dest=Path('report/selection')
root=Path('fit/selection')
def load(f):return json.loads(f.read_text())
def ratio(a,b):return float(a)/b if b else None
def main():
    d=dict(np.load('analysis/selection.npz'))
    e=dict(np.load(root/'eval.npz'))
    assert np.array_equal(e['prefix'],d['prefix'])
    cv=e['fold']
    assert all(len(set(cv[d['key']==k]))==1 for k in set(d['key']))
    first=np.arange(14)
    pair=[];riskstats=[];pf=[];count=[]
    y=d['L'][:,None]
    truth=y<=first
    live=y>=first
    tok=d['X'][:,:14,0]
    model=load(root/'origin.json')['selected']
    models=load(root/'trained.json')['models']
    for name in models:
        f=dict(np.load(root/(name+'.npz')))
        P=f['p'];cut=f['cutoffs']
        assert P.shape==(len(cv),14,16) and cut.shape==(4,4,5)
        assert abs(P.sum(-1)-1).max()<1e-5 and np.all(np.isfinite(cut))
        s=P[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1]
        r=1-s[:,first,first]
        l2=((s-(y[:,:,None]>np.arange(15)))**2).mean(axis=(1,2))
        b=((r-truth)**2).mean(axis=1)
        mae=np.abs(s.sum(2)-y).mean(axis=1)
        nll=-np.log(np.maximum(1e-10,P[np.arange(len(y)),:,y[:,0]])).mean(axis=1)
        for g in ('speed8','speed32'):
            w=d['group']==g
            for k in sorted(set(d['key'][w])):
                a=(d['key']==k)&w
                pf.append(dict(group=g,model=name,key=k,n=a.sum(),brier=l2[a].mean(),error_brier=b[a].mean(),nll=nll[a].mean(),mae=mae[a].mean()))
            for j,q in enumerate((.90,.95,.99,.999)):
                use=live&(tok>=q)&w[:,None]
                total=int(use.sum());nbad=int((use&truth).sum());ngood=total-nbad
                for c,nominal in enumerate((.005,.01,.02,.05,.1)):
                    predict=use&(r>cut[cv,j,c,None])
                    tp=int((predict&truth).sum());fp=int((predict&~truth).sum())
                    riskstats.append(dict(group=g,model=name,confidence=q,train_FPR_target=nominal,eligible=total,errors=nbad,correct=ngood,TP=tp,FP=fp,FN=nbad-tp,TN=ngood-fp,precision=ratio(tp,tp+fp),recall=ratio(tp,nbad),observed_FPR=ratio(fp,ngood),min_threshold=float(cut[:,j,c].min()),max_threshold=float(cut[:,j,c].max())))
    pf=pd.DataFrame(pf)
    pf.to_csv(dest/'M6-prompt.csv',index=False)
    pd.DataFrame(riskstats).to_csv(dest/'T6-fpr.csv',index=False)
    rng=np.random.default_rng(449743)
    for g,z in pf.groupby('group'):
        panels=sorted(z.key.unique());n=len(panels)
        boot=rng.integers(n,size=(10000,n))
        for metric in ['brier','error_brier','nll','mae']:
            mat=z.pivot(index='key',columns='model',values=metric).reindex(panels)
            assert not mat.isnull().any().any()
            for name,refs in [(model,['permuted','matched','swap','B','A']),('H',['constant','shuffle','cross','width','A','B']),('compactD',['B','A','F']),('D',['A','B']),('F',['A','B']),('G',['A','B'])]+[(v+'-multi-'+loss,[v]) for v in sorted(set([model,'A','B','H','compactD','F'])) for loss in ['long','regret','policy','risk']]:
                for ref in refs:
                    if name not in mat:continue
                    diff=(mat[name]-mat[ref]).to_numpy()
                    dist=diff[boot].mean(1)
                    lo,hi=np.quantile(dist,[.025,.975])
                    pair.append(dict(group=g,metric=metric,model=name,base=ref,mean=diff.mean(),lo=lo,hi=hi,wins=(diff<0).sum(),n=n,median=np.median(diff),max_change_omit_one=(np.abs(diff-diff.mean())/(n-1)).max()))
        mask=d['group']==g
        for within in ['strict','timed']:
            w=mask if within=='strict' else mask&d['timed']
            count.append(dict(group=g,sample=within,prompts=len(set(d['key'][w])),prefixes=w.sum(),**{'ge'+str(v):int((d['L'][w]>=v).sum()) for v in (5,8,12,15)}))
    pd.DataFrame(pair).drop_duplicates().to_csv(dest/'M6-extra.csv',index=False)
    pd.DataFrame(count).to_csv(dest/'T7-support.csv',index=False)
    print('T6-FPR',len(riskstats),'M6',len(pair),'head families',len(models))
if __name__=='__main__':main()
