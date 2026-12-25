"""Public reproducibility entry. Operates on sanitized aggregate timing and task scores only."""
import csv, json, gzip, io, math, os, sys, hashlib
from pathlib import Path
import numpy as np

DEPTHS=[3,5,8,12]
ARMS=['AR','STATIC40','F0-CF','F1b-CF','FULL40','NOLOCK40']
M=['9B','4B']
DS=['8K','32K']
B=10000

def require(ok,msg):
    if not ok:raise ValueError(msg)
def content(rs):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
    w.writeheader();w.writerows(rs);return f.getvalue().encode()
def dump(rows):
    return content([{k:('NA' if (isinstance(v,(float,np.floating)) and not np.isfinite(v)) else
          f'{v:.6f}' if isinstance(v,(float,np.floating)) else v) for k,v in row.items()} for row in rows])
def auc(y,p):
    idx=np.argsort(p,kind='stable');q=p[idx];z=y[idx]
    n=int(z.sum());d=len(z)-n
    if n==0 or d==0:return float('nan')
    starts=np.flatnonzero(np.r_[True,q[1:]!=q[:-1]])
    ends=np.r_[starts[1:],len(z)]
    rank=(starts+ends+1)/2
    return float((np.dot(rank,np.add.reduceat(z,starts))-n*(n+1)/2)/(n*d))
def weights(keys,cells,rng):
    w=np.zeros((B,len(keys)),dtype=np.int16)
    for cell in sorted(set(cells)):
        ix=np.where([v==cell for v in cells])[0]
        w[:,ix]=rng.multinomial(len(ix),[1/len(ix)]*len(ix),size=B)
    return w
def interval(q):
    v=np.asarray(q);v=v[np.isfinite(v)]
    if len(v)<.95*B:return dict(lo95=math.nan,hi95=math.nan)
    lo,hi=np.quantile(v,[.025,.975]);return dict(lo95=lo,hi95=hi)
def div(a,b):
    x=np.asarray(a,float);y=np.asarray(b,float)
    return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
def ratio(base,alt,dev,w):
    r=[]
    for i in [0,1]:
        q=(dev==i)
        r.append(div(w[:,q]@base[q],w[:,q]@alt[q]))
    return (np.sqrt(r[0]*r[1])-1)*100
def rate(T,Z,model,ds,rng):
    keys=sorted({r['unit'] for r in T})
    require(len(keys)==16 and len(T)==96,'natural blocks')
    db={(x['unit'],x['arm']):x for x in T}
    def vec(a,k):return np.array([float(db[key,a][k]) for key in keys])
    cells=[(int(db[k,'AR']['gpu']),db[k,'AR']['stratum']) for k in keys]
    require(all(cells.count((i,s))==4 for i in [0,1] for s in ['low','high']),'cells')
    w=weights(keys,cells,rng).astype(float);w=np.vstack([np.ones(len(keys)),w])
    dev=np.array([c[0] for c in cells])
    rates=[];pairs=[];metrics=[];effects=[]
    def val(a,k):return vec(a,k).sum()
    for a in ARMS:
        require(np.array_equal(vec(a,'tokens'),vec('AR','tokens')),'AR lengths')
        n=val(a,'tokens');r=val(a,'rounds');s=val(a,'s')
        rmean=lambda v:float(v/r) if r else math.nan
        rates.append(dict(model=model,dataset=ds,arm=a,requests=16,decode_tps=n/s,decode_xAR=1+ratio(vec('AR','s'),vec(a,'s'),dev,w[:1])[0]/100,
              e2e_tps=(n+len(keys))/val(a,'total_s'),mean_k=rmean(val(a,'k')),accepted=rmean(val(a,'L')),delivery=rmean(n),
              ms_round=rmean(1000*s),reads_per_1k=1000*val(a,'checks')/n,sync_us_round=rmean(val(a,'sync_ns')*.001),
              switch_us_round=rmean(val(a,'switch_ns')*.001),verify=int(val(a,'verify')),tokens=int(n)))
    for a,b in [('F1b-CF','F0-CF'),('FULL40','STATIC40'),('FULL40','NOLOCK40'),('F1b-CF','STATIC40'),('FULL40','F1b-CF')]:
        for clock in ('s','total_s'):
            v=vec(b,clock);u=vec(a,clock);est=ratio(v,u,dev,w)
            pair=dict(model=model,dataset=ds,arm=a,ref=b,metric='decode' if clock=='s' else 'e2e',
                      gain_pct=est[0],**interval(est[1:]),wins=int((u<v).sum()),ties=int((u==v).sum()),losses=int((u>v).sum()))
            for i in (0,1):pair['gpu%d_pct'%i]=100*(v[dev==i].sum()/u[dev==i].sum()-1)
            pairs.append(pair)
    by_m={m:[] for m in range(1,14)}
    for row in Z:
        require(row['unit'] in keys and int(row['j'])==int(row['m'])+2,'score identity')
        by_m[int(row['m'])].append(row)
    ids=None
    for m,grp in by_m.items():
        pts=[(z['unit'],z['point']) for z in grp]
        if ids is None:ids=pts
        require(len(set(pts))==len(pts)>0 and pts==ids,'missing scores')
        y=np.array([int(z['hit']) for z in grp])
        require(np.isin(y,[0,1]).all(),'binary')
        if m>1: require(np.all(y<=last),'prefix labels')
        last=y
        idx=np.array([keys.index(z['unit'])for z in grp]);total=np.bincount(idx,minlength=len(keys))
        loss={}
        for a in ['STATIC40','F0-CF','F1b-CF','FULL40']:
            p=np.array([float(z[a]) for z in grp])
            require(np.all((p>=0)&(p<=1)),'probability')
            if m==1:
                if a=='F0-CF':first=p
                if a=='F1b-CF':require(np.array_equal(first,p),'m=1 mismatch')
            loss[a]=(p-y)**2
            metrics.append(dict(model=model,dataset=ds,m=m,target=m+2,arm=a,prompts=int(sum(total>0)),points=len(y),positives=int(sum(y)),
               rate=y.mean(),pred=p.mean(),auroc=auc(y,p),brier=loss[a].mean()))
        diff=loss['F0-CF']-loss['F1b-CF']
        b=div(w@np.bincount(idx,weights=diff,minlength=len(keys)),w@total)
        effects.append(dict(model=model,dataset=ds,m=m,target=m+2,F0_minus_F1b_brier=b[0],**interval(b[1:])))
    return rates,pairs,metrics,effects

def cost(C,model,ds,rng):
    keys=sorted({r['unit'] for r in C})
    require(len(keys)==8 and len(C)==136,'cost coverage')
    db={(t['unit'],t['arm'],int(t['rep'])):t for t in C}
    cells=[(int(db[k,'AR',0]['gpu']),db[k,'AR',0]['stratum'])for k in keys]
    require(all(cells.count((i,s))==2 for i in range(2) for s in ('high','low')),'cost cells')
    wt=weights(keys,cells,rng).astype(float)
    dev=np.array([c[0]for c in cells]);results=[];paired=[]
    for k in DEPTHS:
        per=[]
        for u in keys:
            arr=[]
            for rep in (0,1):
                l=db[u,'LOCK'+str(k),rep];r=db[u,'READ'+str(k),rep]
                require(all(r[name]==l[name]for name in ['gpu','stratum','tokens','verify','rounds','k','L']),'mismatched pair')
                require(l['tokens']==db[u,'AR',0]['tokens'],'cost AR')
                n=int(r['rounds'])
                require(int(r['checks'])==n*k and int(l['checks'])==n*(k-1) and int(l['k'])==n*k,'check count')
                delta=lambda c:float(r[c])-float(l[c])
                diff=[delta('s')*1e6,delta('forward_ns')*.001,delta('sync_ns')*.001,delta('wall_ns')*.001]
                count=int(l['verify'])
                require(count>=n,'verify count')
                arr.append([*diff,count,n,float(l['s'])*1e6,float(r['s'])*1e6])
                paired.append(dict(model=model,dataset=ds,unit=u,gpu=l['gpu'],k=k,rep=rep,first=('READ' if r['job_id']<l['job_id'] else 'LOCK'),
                        verify=count,emitted_rounds=n,delta_decode_us=diff[0],delta_per_verify_us=diff[0]/count if count else math.nan))
            require(paired[-1]['first']!=paired[-2]['first'],'AB/BA')
            per.append(np.sum(arr,axis=0))
        v=np.array(per)
        T=v.sum(axis=0);require(T[4]>0 and T[5]>0,'no cost data')
        v0=div(wt@v[:,0],wt@v[:,4])
        stats=dict(model=model,dataset=ds,k=k,requests_per_arm=16,subjects=len(keys),verifies=int(T[4]),emitting=int(T[5]),
                    delta_us_per_verify=T[0]/T[4],**interval(v0),lock_us=T[6]/T[4],read_us=T[7]/T[4],
                    forward_delta_us=T[1]/T[5],wait_delta_us=T[2]/T[5],round_delta_us=T[3]/T[5])
        for i in (0,1):
            t=v[dev==i].sum(axis=0)
            stats[f'gpu{i}_us']=t[0]/t[4] if t[4] else np.nan
        results.append(stats)
    return results,paired

def compute(dest):
    with open(dest/'timings.csv',encoding='utf-8',newline='')as f:raw=list(csv.DictReader(f))
    with gzip.open(dest/'scores.csv.gz','rt',encoding='utf-8',newline='')as f:scores=list(csv.DictReader(f))
    require(len(raw)==928 and len(set(r['job_id']for r in raw))==928,'incomplete requests')
    rng=np.random.default_rng(446)
    result={x:[]for x in ['throughput','paired','prediction','brier','cost','cost_pairs']}
    for model in M:
        for ds in DS:
            use=lambda r:r['model']==model and r['dataset']==ds
            t=[r for r in raw if use(r)]
            n=[x for x in t if x['stage'] in ('baseAR','natural')]
            c=[x for x in t if x['stage'] in ('costAR','cost')]
            a=rate(n,[z for z in scores if use(z)],model,ds,rng)+cost(c,model,ds,rng)
            for group,stats in zip(result,a,strict=True):result[group].extend(stats)
    return result

def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(dest):
    for row in (dest/'CHECKSUMS.sha256').read_text().splitlines():
        h,n=row.split('  ',1)
        require(Path(n).name==n and checksum(dest/n)==h,'file changed '+n)
    result=compute(dest)
    for k,t in result.items():
        with (dest/(k+'.csv')).open(encoding='utf-8',newline='')as f:old=list(csv.DictReader(f))
        require(len(old)==len(t),'table length')
        for r,p in zip(t,old):
            require(r.keys()==p.keys(),'header')
            for key,v in r.items():
                if isinstance(v,str):require(v==p[key],key)
                elif np.isnan(v):require(p[key]=='NA',key)
                else:require(abs(float(p[key])-float(v))<.0000011,key)
    print('RECOMPUTED 6 tables from sanitized observations')
if __name__=='__main__': verify(Path(__file__).resolve().parent)
