"""Nested prompt groups for stop-vs-continuation training. No held-out outcomes in selection."""
from jointR import *
from plan import write
from scan_analysis import csvout,oracle
from sklearn.metrics import roc_auc_score,average_precision_score
import sys,json,os,time
def metrics(p,d,k,I,N,T):
    s=np.cumsum(p[...,1:][...,::-1],2)[...,::-1];pos=np.arange(14)
    Y=d['L'][I,None];y=(Y[:,:,None]>np.arange(15));err=(Y<=pos)
    risk=1-s[:,pos,pos];a=np.arange(len(Y));pred=s.sum(2)
    ece=np.abs(np.bincount(np.minimum(np.floor(10*risk.clip(0,1)),9).astype(int).ravel(),(risk-err).ravel())).sum()/risk.size
    def ratio(z):return float(np.mean(z)) if z.size else None
    top=(Y[:,0]>=8)
    return dict(nll=-np.log(p[a,:,Y[:,0]].clip(1.e-10)).mean(),brier=np.mean((s-y)**2),ece=ece,mae=np.abs(pred-Y).mean(),
        auc=roc_auc_score(err.flatten(),risk.flatten()) if np.unique(err).size==2 else None,pr=average_precision_score(err.flatten(),risk.flatten()) if err.sum() else None,
        recall8=ratio(k[top]>=7),missed=ratio(np.maximum(0,Y[:,0]-k-1)),wasted=ratio(np.maximum(0,k+1-Y[:,0])),avg_k=(k+1).mean(),
        tok_s=N[I][a,k].sum()/T[I][a,k].sum(),prefixes=int(I.sum()),questions=len(set(d['key'][I])))
def spec(name):
    z=name.split('-')
    return z[0],z[1] if len(z)>1 else 'multi',z[2] if len(z)>2 else 'ce'
def setup(d,fold,held,fee):
    tr=fold!=held;rate,T,book=costs(d,tr,True,fee)
    N=1+np.minimum(d['L'][:,None],np.arange(1,16))
    real=d['timed']
    measured=d['rawT'].copy()
    for g in DATASETS:measured[d['group']==g]+=book[g]['extra']
    TM=np.where(real[:,None],measured,T)
    assert np.all(N[real]==d['rawN'][real])
    return tr,N,rate,T,TM,book
def getfit(x,d,mask,arch,loss,U,gg=None,epochs=24):
    return training(x,d['L'],mask,arch,loss,U,d['timed'],gg,epochs)
def infer(x,model):
    return predict(torch.as_tensor(x),bind(model,'cpu'),model['arch']).detach().numpy()
def nested(d,fold,held,fee):
    tr=fold!=held;gain=np.zeros((len(fold),14))
    x=feature(d,'A')
    for j in range(4):
        if j==held:continue
        both=tr&(fold!=j);rr,tt,bb=costs(d,both,True,fee)
        cut=fold==j
        m=getfit(x,d,both,'multi','ce',np.zeros_like(tt),epochs=16)
        p=infer(x[cut],m);a=decisions(p,tt[cut],rr[cut])
        T=d['rawT'][cut].copy()
        for g in DATASETS:T[d['group'][cut]==g]+=bb[g]['extra']
        gain[cut]=continuation(a,d['rawN'][cut]-rr[cut]*T)
    return gain
def match_cross(d,fold):
    # Match same task/input band and decision depth on current probability + relative position.
    # Held-out and training sets remain disjoint because donors stay within one fold.
    from scipy.spatial import cKDTree
    p=d['X'][:,:14,0]
    other=np.full_like(p,-1,dtype=int)
    for f in range(4):
        for g,task in set(zip(d['group'],d['task'])):
            ix=np.flatnonzero((fold==f)&(d['group']==g)&(d['task']==task))
            if len(set(d['key'][ix]))<2:continue
            for m in range(14):
                vals=np.column_stack((p[ix,m],d['pos'][ix]/40960))
                for key in np.unique(d['key'][ix]):
                    sel=d['key'][ix]==key
                    _,jj=cKDTree(vals[~sel]).query(vals[sel])
                    other[ix[sel],m]=ix[~sel][jj]
    return other
def _single(name):return train_model(name)
def train(title,models):
    folder=Path('fit')/title;folder.mkdir(parents=True,exist_ok=True)
    d=dict(np.load(f'analysis/{title}.npz'));fold=panel_folds(d)
    assert set(fold)=={0,1,2,3};print(title,'fold samples',np.bincount(fold),flush=True)
    book=None
    measurement=read(Path('checks/priceS.json'))
    assert measurement["tag"]=="fastprice"
    import csv
    with open('analysis/fastprice-components.csv') as f:
        price=[float(r['wall_us']) for r in csv.DictReader(f) if r['name']=='native_decision']
    fee=measurement['fee']
    assert len(price)>40 and abs(fee-np.median(price)*1e-6)<1e-12
    print('binding measured action fee',fee,'seconds, samples',len(price),flush=True)
    cache=[setup(d,fold,j,fee) for j in range(5)]
    gain={}
    if any(spec(n)[2] in ('regret','policy') for n in models):
        for j in range(5):gain[j]=nested(d,fold,j,fee)
    if gain:np.savez_compressed(folder/'continuations.npz',**{str(k):v for k,v in gain.items()})
    rate,T,TM=[np.empty_like(cache[0][i]) for i in (2,3,4)]
    for j in range(4):
        cut=fold==j;tr,N,rr,tt,tm,B=cache[j]
        rate[cut]=rr[cut];T[cut]=tt[cut];TM[cut]=tm[cut]
        assert not set(d['key'][tr])&set(d['key'][cut])
    write(folder/'book.json',cache[4][-1])
    np.savez_compressed(folder/'eval.npz',N=N,rate=rate,T=T,TM=TM,fold=fold,key=d['key'],prefix=d['prefix'])
    match=read(folder/'matched-parent.json')
    history=[np.load('fit/'+title+'-history'+str(held)+'.npz')['H'] for held in range(5)]
    from perturbR import permute
    if not (folder/'shuffled.npz').exists():permute(title)
    perm=np.load(folder/'shuffled.npz')['H']
    rng=np.random.default_rng(446)
    # The same permutation is used for all actions at a given prefix. Never take
    # a later verification from this request. Use an earlier state or the cold state.
    earlier=np.arange(len(fold))
    for key in set(d['key']):
        z=np.flatnonzero(d['key']==key)
        z=z[d['pos'][z].argsort()]
        local=np.random.default_rng(int(sha256(key.encode()).hexdigest()[:8],16))
        for j,r in enumerate(z):earlier[r]=z[local.integers(j)] if j else r
    cross=match_cross(d,fold)
    np.savez_compressed(folder/'permutations.npz',earlier=earlier,cross=cross)
    def one(name):
        rows=[]
        variant,arch,loss=spec(name)
        var=match if variant in ("permuted","matched","swap") else variant
        cachebase=Path("fit")/read(folder/"origin.json")["title"]
        cached=name in SCREEN
        if cached:out0=np.load(cachebase/(name+".npz"))
        out=np.empty((len(fold),14,16),dtype='f');f=folder/(name+'.npz')
        thresholds=np.empty((4,4,5))
        if cached:
            out=out0["p"];thresholds=out0["cutoffs"];write(folder/(name+".json"),read(cachebase/(name+".json")))
        for held in ([] if cached else range(5)):
            tr,_,r,t,tm,b=cache[held];U=N-r*tm
            h=history[held]
            if variant in ('shuffle','permuted'):h=perm[held]
            if variant=='constant':h=np.broadcast_to(h[tr].mean(0),h.shape)
            x=feature(dict(d,H=h),var)
            if variant in ('cross','swap'):
                which=np.array(columns(var)[17:])-17
                x[:,:,17:]=h[cross][:,:,which]
                x[:,:,17:][cross<0]=0
            if variant=='matched':x=np.tile(d['F'],(1,1,24))[:,:,:x.shape[2]].copy()
            if variant in ('width','matched'):
                # exact input width and parameter count. Fixed functions of the current draft only.
                x[:,:,17:]=np.tanh(x[:,:,17:]*np.linspace(.05,3,x.shape[2]-17,dtype='f')[None,None,:])
            model=getfit(x,d,tr,arch,loss,U,gain.get(held))
            if held==4:
                write(folder/(name+'.json'),dict(model,features=variant,loss=loss,train_prompts=sorted(set(d['key'])),scope=title))
            else:
                out[~tr]=infer(x[~tr],model)
                # Fit thresholds using training rows only, then measure actual false stop on held-out prompts.
                pred=infer(x[tr],model);s=pred[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1]
                mm=np.arange(14);risk=1-s[:,mm,mm]
                for i,q in enumerate((.9,.95,.99,.999)):
                    use=(d['L'][tr,None]>mm)&(d['X'][tr,:14,0]>=q)
                    thresholds[held,i]=np.quantile(risk[use],1-np.array([.005,.01,.02,.05,.1]),method='higher') if use.any() else 1.
        assert np.isfinite(out).all() and out.min()>=0 and np.max(np.abs(out.sum(-1)-1))<1e-5
        np.savez_compressed(f,p=out,cutoffs=thresholds)
        act=select(decisions(out,T,rate))
        for group in DATASETS:
            for sample in ('all','timed'):
                cut=(d['group']==group)&(True if sample=='all' else d['timed'])
                if not cut.any():continue
                stats=metrics(out[cut],d,act[cut],cut,N,TM)
                rows.append(dict(model=name,group=group,sample=sample,**stats))
        print(name,[(z['group'],round(z['nll'],4),round(z['tok_s'],3)) for z in rows if z['model']==name and z['sample']=='all'],flush=True)
        return rows
    workers=min(int(os.environ.get("TRAIN_JOBS","5")),len(models))
    if workers==1:rows=sum([one(n) for n in models],[])
    else:
        # No GPU context. Hold the immutable history tables and fold costs in shared COW pages.
        import multiprocessing
        global train_model
        train_model=one
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            rows=sum(pool.map(_single,models,chunksize=1),[])
    csvout(Path('analysis')/(title+'-cv.csv'),rows)
    write(folder/'trained.json',dict(models=models,source=file_hash(Path('analysis')/(title+'.npz')),folds=4,fee_override=fee))
SCREEN=list('ABCDEFGH')+['compactD','compactR','compactL','lean','cal','match','length','constant','cross','shuffle','width','W1','W4','W8','W16','Wema']
if __name__=='__main__':
    torch.set_num_threads(1);title=sys.argv[1]
    folder=Path('fit')/title
    match=read(folder/'matched-parent.json')
    aux=read(folder/'origin.json')
    models=SCREEN+['permuted','matched','swap']+[variant+'-'+arch for variant in dict.fromkeys(['A','B','H',match]) for arch in ('logit','hazard','mlp','mlp2')]+[v+'-multi-'+loss for v in dict.fromkeys(['A','B','H',match,aux['D'],aux['F']]) for loss in ('long','regret','policy','risk')]
    train(title,models)
