"""OOF P3-P6. Only complete, strictly nested all-k clocks enter the throughput comparison."""
from trainR import *
from plan import write
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_recall_curve
from packageR import entry
def estimates(d,k,ii,N,T,rho):
    idx=np.flatnonzero(ii);a=k[idx];ch=idx,a
    L=d['L'][ii];n=N[ch];secs=T[ch]
    rate=n.sum()/secs.sum()
    util=N[ii]-rho[ii]*T[ii];reg=util.max(1)-util[np.arange(len(a)),a]
    early=(a+1<L);late=(a+1>L)
    # Per-position regret of the committed STOP vs trying one extra, same prefix.
    kk=(a+1).clip(max=14)
    step=((util[np.arange(len(a)),kk]>util[np.arange(len(a)),a])&(kk>a))
    def avg(y):return float(np.mean(y)) if len(y) else None
    return dict(tok_s=rate,tokens=int(n.sum()),seconds=secs.sum(),prefixes=len(L),questions=len(np.unique(d['key'][ii])),k=avg(a+1),N=avg(n),
      false_stop=avg(early),positive_one_step=avg(step),wasted=avg(np.maximum(0,a+1-L)),missed=avg(np.maximum(0,L-a-1)),
      keep8=avg(a[L>=8]>=7),keep12=avg(a[L>=12]>=11),keep15=avg(a[L>=15]>=14),waste_regret=avg(reg*late),miss_regret=avg(reg*early),regret=avg(reg))
def fees():
    samples=pd.read_csv('analysis/fastprice-components.csv')
    by=samples[samples.name=='native_feedback'].groupby('mode').wall_us.median()
    return ((by-by['none']).clip(lower=0)*1.e-6).to_dict()
def old_fees():
    # Differential feedback per verification, net of an empty marker pair.
    p=Path('analysis/costsR-components-summary.csv')
    fp=pd.read_csv(p);rt=fp[fp.component=='target_feedback_total'].set_index('mode').wall_us
    return ((rt-rt['none'])*1.e-6).to_dict()
def evaluate(title):
    folder=Path('fit')/title;dest=Path('report')/title;dest.mkdir(parents=True,exist_ok=True)
    d=dict(np.load('analysis/'+title+'.npz'));ev=dict(np.load(folder/'eval.npz'))
    assert np.array_equal(d['prefix'],ev['prefix'])
    fold=ev['fold'];N=ev['N'];C=ev['T'];TM=ev['TM'];rho=ev['rate']
    data=read(folder/'trained.json');models=data['models']
    odds=[];long=[];curves=[];out=[];high=[];oracle_rows=[];depth=[];cal=[];shifts=[];evidence=[]
    book=fees()
    cc=pd.read_csv('analysis/'+title+'-controls.csv').set_index('prefix')
    def ledger(k,g,title,charge):
        u=(d['group']==g)&d['timed']
        oracle_rows.append(dict(group=g,method=title,**estimates(d,k,u,N,d['rawT']+charge,rho)))
        for j in range(15):depth.append(dict(group=g,method=title,k=j+1,n=(k[u]==j).sum(),share=(k[u]==j).mean()))
    for g in DATASETS:
        u=(d['group']==g)&d['timed']
        o,r=oracle(N[u],d['rawT'][u]);K=np.zeros(len(d['L']),int);K[u]=o
        ledger(K,g,'Oracle',0.)
        for h in range(1,16):ledger(np.full_like(K,h-1),g,'Fixed-'+str(h),0.)
        for name in cc.method.unique():
            a=cc[cc.method==name].loc[d['prefix'][u]];K[u]=a.k.to_numpy().astype(int)-1
            ch=np.zeros_like(rho);ch[u,0]=a.charge.values;ledger(K,g,name,ch)
    first=np.arange(14)
    for name in models:
        p=np.load(folder/(name+'.npz'))['p'];var,arch,loss=spec(name)
        mode='none' if var in ('width','matched','constant') else entry(dict(features=read(folder/'matched-parent.json') if var in ('permuted','swap') else var),{})['feedback']
        T=TM+book[mode]
        s=p[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1];risk=1-s[:,first,first]
        targets=(d['L'][:,None]<=first);eligible=(d['L'][:,None]>=first)
        for rule,edge in [('look',0.),('myopic',0.),('threshold',.80)]+([('threshold',float(t)) for t in [.20,.35,.50,.60,.70,.75,.85,.90,.95,.975,.99]] if name in ['A','B','D','F','G','H','lean','compactR','compactD','compactL','H-multi-regret','B-multi-regret'] else []):
            k=select(decisions(p,C,rho,rule,edge))
            for g in DATASETS:
                u=(d['group']==g)&d['timed']
                z=dict(group=g,model=name,rule=rule,edge=edge,**estimates(d,k,u,N,T,rho))
                if rule=='threshold':long.append(z)
                if rule!='threshold' or edge==.80:odds.append(z)
                if rule!='look':continue
                ledger(k,g,name,T-d['rawT'])
                a=d['group']==g;stats=metrics(p[a],d,k[a],a,N,T)
                A=risk[a].clip(1e-7,1-1e-7);b=targets[a]
                bce=-np.where(b,np.log(A),np.log1p(-A)).mean()
                actual=estimates(d,k,u,N,T,rho)
                del stats['tok_s']
                out.append(dict(group=g,model=name,features=var,arch=arch,loss=loss,feedback=mode,bce=bce,**stats,paired_n=actual['prefixes'],paired_tok_s=actual['tok_s'],paired_miss=actual['false_stop'],paired_step_miss=actual['positive_one_step'],feedback_us=book[mode]*1e6,shared_decision_proxy_us=data['fee_override']*1e6))
                for binid in range(10):
                    jj=(np.minimum((A*10).astype(int),9)==binid)
                    if jj.any():cal.append(dict(group=g,method=name,bin=binid,n=jj.sum(),pred=A[jj].mean(),emp=b[jj].mean()))
                for th in [.90,.95,.99,.999]:
                    yes=a[:,None]&eligible&(d['X'][:,:14,0]>=th)
                    prob=risk[yes];truth=targets[yes]
                    row=dict(group=g,method=name,conf=th,n=len(prob),errors=int(truth.sum()),rate=truth.mean() if len(prob) else None)
                    if len(np.unique(truth))==2:
                        row.update(auc=roc_auc_score(truth,prob),pr=average_precision_score(truth,prob))
                        if name in ('A','B','H','D','F','lean','compactR','compactD','compactL') and th==.95:
                            pp,rr,ss=precision_recall_curve(truth,prob)
                            for vi in np.unique(np.linspace(0,len(ss)-1,min(301,len(ss)),dtype=int)):
                                curves.append(dict(group=g,method=name,conf=th,cut=ss[vi],precision=pp[vi],recall=rr[vi]))
                    high.append(row)
                if var in ('A','B','F','D','H','lean','compactR','compactD','compactL','G','cal','match'):
                    q=np.c_[1-s[a,0,0],s[a,0,7],s[a,0,11],s[a,0,14]]
                    for j,L in enumerate(d['L'][a]):
                        shifts.append(dict(group=g,method=name,key=d['key'][a][j],m=1,label=L,pred_L=s[a,0].sum(1)[j],p_reject=q[j,0],long8=q[j,1],long12=q[j,2],long15=q[j,3]))
        if loss=='ce' and arch=='multi':
            k=select(decisions(p,C,rho))
            # Held-out deployment continuation, compared only with current legal actions.
            U=N-rho*T
            delta=continuation(decisions(p,C,rho),U)
            best=U[:,::-1].copy();best=np.maximum.accumulate(best,1)[:,::-1]
            np.savez_compressed(folder/(name+'-heldout-actions.npz'),k=k+1,utility=U[d['timed']],regret_stop=(best-U)[d['timed']],continue_delta=delta[d['timed']],prefix=d['prefix'][d['timed']])
    for name,rows in [('T2',out),('T3',[r for r in out if r['features'] in ['A','B','H'] and r['loss']=='ce']),('T4',[r for r in out if r['arch']=='multi']),('T5',odds),('T6',high),('T7',[r for r in odds if r['rule']=='look']),('T9',oracle_rows),('M5',long),('depth',depth),('calibration',cal),('err_pr',curves),('prediction',shifts)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False,float_format='%.10g')
    print(title,'evaluated',len(out),flush=True)
if __name__=='__main__':evaluate(sys.argv[1])
