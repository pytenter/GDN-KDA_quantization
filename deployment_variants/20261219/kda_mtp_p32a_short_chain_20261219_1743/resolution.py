"""Resolution within requests vs between requests. Does not change any prediction or action."""
from features import *
def resolution(d):
    meta=rows(d/'inputs.csv')
    models=read(d/'short.json')
    pr=[r for r in stream(d/'probabilities.jsonl.gz') if not r['terminal']]
    records=[];within=[];supp=[]
    for band in BANDS:
        rows_b=[r for r in pr if r['band']==band]
        bt=Boot(meta,band);ix=bt.indexes(rows_b)
        for m in [1,2]:
            y=np.array([int(r['L']>m) for r in rows_b])
            cut=np.array([models[str(r['fold'])]['cost'][band]['q%d'%(m+1)] for r in rows_b])
            for f in groups(m):
                s=np.array([r[f+'_'+str(m)] for r in rows_b])
                vals=[]
                ident=dict(band=band,task='q%d'%(m+1),feature=f)
                for j,key in enumerate(bt.keys):
                    x=s[ix==j];u=y[ix==j]
                    v=x[u==1];w=np.sort(x[u==0])
                    if len(v)*len(w):
                        auc=(np.searchsorted(w,v,'right')+np.searchsorted(w,v,'left')).mean()/(2*len(w))
                        vals.append((j,auc))
                    else:auc=''
                    records.append(dict(**ident,key=key,n=len(u),positives=int(u.sum()),avg_score=x.mean(),within=auc))
                ids,area=map(np.asarray,zip(*vals))
                ls,hs=ci(bt.dist(ids,area,np.ones(len(ids))))
                ks=(s>cut) if m==2 else (s<=cut)
                within.append(dict(**ident,valid_prompts=len(ids),mean_auc=area.mean(),lo=ls,hi=hs,median_auc=np.median(area),act=int(ks.sum()),act_prompts=len(set(ix[ks]))))
                for label,mask in [('below',s<=cut),('above',s>cut),('near',abs(s-cut)<=0.05)]:
                    avg=lambda a:float(a[mask].mean()) if mask.any() else ''
                    supp.append(dict(**ident,sample=label,n=mask.sum(),observed=avg(y),estimated=avg(s),threshold=avg(cut)))
    write(d/'within_prompt.csv',within);write(d/'prompt_auc.csv',records);write(d/'price_calibration.csv',supp)
if __name__=='__main__':resolution(Path(sys.argv[1]))
