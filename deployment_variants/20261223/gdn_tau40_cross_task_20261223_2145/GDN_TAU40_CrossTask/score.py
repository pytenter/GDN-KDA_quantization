"""Statistics for the short-prompt pilot. Refit fixed depth within each paired bootstrap sample."""
import argparse, collections, csv, json, math
from pathlib import Path
import numpy as np
from prepare import BASE, SOURCES, ARMS, MODELS, FIXED, check, validsha, filehash, csvbytes, immutable, dump
B=10000
CV='Fixed-CV1-8'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(d):
    q=json.loads((d/'queue.json').read_bytes())
    check(q['base']==BASE and q['arms']==ARMS,'wrong experiment')
    for fn,k in [('jobs.csv','jobs_sha256'),('selection.csv','selection_sha256'),('private/messages.jsonl','inputs_sha256')]:
        check(filehash(d/fn)==q[k],'changed '+fn)
    protocol=filehash(d/'protocol.json')
    jobs=read(d/'jobs.csv')
    rows=read(d/'gpu0.csv')+read(d/'gpu1.csv')
    check(len(jobs)==len(rows)==len({r['job_id'] for r in rows})==q['physical']==2880,'missing or duplicate requests')
    check(len(set(r['raw_sha'] for r in rows))==len(rows),'reused receipts')
    index={};info={}
    for j,r in zip(jobs,rows,strict=True):
        name=j['job_id']
        check(all(r[k]==v for k,v in j.items()),name+' queue mismatch')
        check(r['fresh']==r['ids_equal']=='1' and r['protocol']==protocol and r['run_id']==d.name,name+' audit')
        check(all(validsha(r[k]) for k in ('raw_sha','output_sha256','input_sha256')),name+' digest')
        n,f,y=map(int,[r['output_tokens'],r['first_tokens'],r['decode_tokens']])
        t,b,s=map(float,[r['seconds'],r['ttft'],r['decode_seconds']])
        check(n==f+y and f==1 and 1<=n<=1024 and r['stop'] in ('stop','length') and int(r['input_tokens'])>0,name+' tokens')
        check(all(math.isfinite(x) for x in (t,b,s)) and t>=b>0 and s>=0 and (s>0 or y==0) and abs(t-b-s)<1e-6,name+' clock')
        u=r['unit'];meta=r['dataset'],int(r['gpu']),int(r['fold'])
        check(info.setdefault(u,meta)==meta,name+' subject')
        i=r['model'],u,int(r['turn']),r['method']
        check(i not in index,name+' duplicate cell')
        index[i]=r
    for u,(ds,_,_) in info.items():
        for m in MODELS:
            for t in range(1,3 if ds=='MT' else 2):
                ref=index[m,u,t,'ar']
                for arm in ARMS:
                    x=index[m,u,t,arm]
                    check(all(x[k]==ref[k] for k in ('input_sha256','input_tokens','output_sha256','output_tokens',
                          'first_tokens','decode_tokens','stop')),x['job_id']+' AR pairing')
                    if t==2:check(x['history_sha256']==index[m,u,1,'ar']['output_sha256'],'second turn source')
    check(collections.Counter(r[0] for r in info.values())=={'MT':16,'GSM':32,'HE':32},'units')
    return index,info

def solve(x,gpu,fold,w):
    # x shape = subjects x methods x two clocks. One conversation is one subject.
    cells=np.zeros((len(w),2,len(ARMS)+1,2),dtype=float)
    # Fold-specific time totals. Equal delivered counts across methods permit selection by time.
    ftime=np.zeros((len(w),4,2,len(ARMS),2))
    for f in range(4):
        for g in range(2):
            ok=(gpu==g)&(fold==f)
            ftime[:,f,g]=(w[:,ok]@x[ok].reshape(ok.sum(),-1)).reshape(len(w),len(ARMS),2)
    cells[:,:,:-1]=ftime.sum(axis=1)
    picks=[]
    for f in range(4):
        training=np.take(ftime[:,:,:,1:9,0],[k for k in range(4) if k!=f],axis=1).sum(axis=(1,2))
        best=np.argmin(training,axis=1)+1
        picks.append(int(best[0]))
        for g in (0,1):cells[:,g,-1]+=ftime[np.arange(len(w)),f,g,best,:]
    check(np.all(cells>0),'empty bootstrap cell')
    return cells,picks
def stats(index,info):
    rates=[];effects=[];picks=[];checkpoints=[]
    rng=np.random.Generator(np.random.PCG64(446))
    for ds in SOURCES:
        keys=sorted(u for u in info if info[u][0]==ds)
        gpu=np.array([info[u][1] for u in keys]);fold=np.array([info[u][2] for u in keys])
        w=np.ones((B+1,len(keys)),dtype=float)
        for g in range(2):
            for f in range(4):
                sel=(gpu==g)&(fold==f);n=int(sel.sum())
                check(n==(2 if ds=='MT' else 4),'fold size')
                w[1:,sel]=rng.multinomial(n,[1/n]*n,size=B)
        turns=[1,2] if ds=='MT' else [1]
        for m in MODELS:
            def total(u,arm,col):return sum(float(index[m,u,t,arm][col]) for t in turns)
            x=np.array([[[total(u,a,c) for c in ('decode_seconds','seconds')] for a in ARMS] for u in keys])
            amounts=np.array([[sum(total(u,'ar',c) for u in keys if info[u][1]==g) for c in ('decode_tokens','output_tokens')] for g in (0,1)])
            check(np.all(amounts>0),'empty token cell')
            z,best=solve(x,gpu,fold,w)
            for f,k in enumerate(best):
                picks.append(dict(model=m,dataset=ds,fold=f,k=k,heldout_units=int((fold==f).sum())))
            order=ARMS+[CV]
            for j,arm in enumerate(order):
                rec=dict(model=m,dataset=ds,arm=arm,subjects=len(keys),requests=len(keys)*len(turns))
                for metric,c in [('decode',0),('e2e',1)]:
                    rec[metric+'_tps']=amounts[:,c].sum()/z[0,:,j,c].sum()
                    rec[metric+'_xAR']=np.exp(np.log(z[0,:,0,c]/z[0,:,j,c]).mean())
                    if arm=='linearTau11':continue
                    ref=ARMS.index('linearTau11')
                    ratio=z[:,:,j,c]/z[:,:,ref,c]
                    gain=np.expm1(np.log(ratio).mean(axis=1))*100
                    lo,hi=np.quantile(gain[1:],[.025,.975])
                    virtual=x[np.arange(len(keys)),np.asarray(best)[fold],c] if arm==CV else x[:,j,c]
                    delta=virtual-x[:,ref,c]
                    effects.append(dict(model=m,dataset=ds,metric=metric,baseline=arm,units=len(keys),gain_pct=gain[0],lo95=lo,hi95=hi,
                                        gpu0_pct=100*(ratio[0,0]-1),gpu1_pct=100*(ratio[0,1]-1),
                                        wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum())))
                rates.append(rec)
            primary=[r for r in effects if r['dataset']==ds and r['model']==m and r['metric']=='decode' and r['baseline'] in (CV,'svip-tuned','svip-h16','v3')]
            checkpoints.append(dict(model=m,dataset=ds,positive_vs_cv_and_svip=bool(all(float(r['gain_pct'])>0 for r in primary if r['baseline'] in (CV,'svip-tuned'))),
                                    cv_at_upper_boundary=8 in best,comparisons={r['baseline']:round(float(r['gain_pct']),3) for r in primary}))
    return rates,effects,picks,checkpoints
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    d=p.parse_args().run.resolve()
    a,b,c,e=stats(*load(d))
    for name,rows in zip(['rates','effects','folds'],[a,b,c]):
        immutable(d/'stats'/(name+'.csv'),csvbytes(rows))
    immutable(d/'stats/summary.json',dump(dict(seed=446,bootstrap=B,conditions=e,interpretation='exploratory; paired unadjusted intervals; no quality evaluation')))
    print('PASS | paired 6 cells | 10,000 bootstrap replications with fixed-depth reselection')
