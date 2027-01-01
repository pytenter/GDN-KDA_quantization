"""Paired analysis. Inputs and outputs of this module have no GPU dependencies."""
from collections import Counter, defaultdict
import csv, hashlib, math
from pathlib import Path
import numpy as np

MODELS=('9B','4B')
TASKS=('MT','GSM','8K','RB','AH')
N=dict(MT=64,GSM=128,RB=80,AH=80,**{'8K':32})
ARMS=('ar','static5','stepwise','single104')
PAIRS=((2,1),(3,2),(3,1))
LABEL=('AR','S5','Step','DL')
METRICS=('output','time','calls','depth','decode','e2e')
BOOT=50000
OLD_SHA='e30557e3967e7579e25a9a7e05a0a26409283d6848f7bf2793694163d89b78db'
JOBS_SHA='f6b750ae024e5431b37da4957c56046eef0f1bcbcfb021fcb7e133d296487d48'
REF_SHA='c9cfab97a3dabcf33b112f98d9be2050689f92455da4e824b8b02cbae11d9e38'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pinned(f,s):
    require(sha(f)==s,'data drift '+str(f))
    return rows(f)
def validate(old,new,plan,ref):
    require(len(old)==2048 and len(new)==len(plan)==1536 and len(ref)==384,'wrong panel sizes')
    for a,b in zip(new,plan):
        require(all(a[k]==v for k,v in b.items()),'job mismatch '+b['job_id'])
        require(a['model']==MODELS[int(a['gpu'])] and a['audit_ok']=='1','binding/audit')
    earlier={(r['model'],r['unit']):r for r in ref}
    drift=[]
    groups=defaultdict(dict)
    for r in old+new:
        m,d,u,t,a=[r[k] for k in ('model','dataset','unit','turn','arm')]
        key=m,d,u,t
        require(m in MODELS and d in TASKS and a in ARMS and a not in groups[key],'unexpected/duplicate '+str(key))
        groups[key][a]=r
        cap=int(r['cap']); nt=int(r['output_tokens']); dt=int(r['decode_tokens'])
        require(cap==(4096 if d=='8K' else 1024) and 1<=nt<=cap and dt==nt-1 and r['ids_equal']=='1','bad count')
        require(r['stop']=='stop' or (r['stop']=='length' and cap==nt),'finish')
        dec,sec,ttft=[float(r[k]) for k in ('decode_seconds','seconds','ttft')]
        require(math.isfinite(sec) and 0<=dec<sec and (dt==0 or dec>0) and math.isclose(sec,dec+ttft,abs_tol=1e-7),'bad timing')
        if d not in ('MT','GSM'):
            prior=earlier[m,u]
            require(prior['dataset']==d and prior['input_tokens']==r['input_tokens'],'changed input length '+u)
            if a=='single104':
                diff=[k for k in ('output_tokens','stop','proposed','accepted','rounds','calls') if r[k]!=prior[k]]
                drift.append(dict(model=m,dataset=d,unit=u,changed_fields=' '.join(diff)))
        if a=='ar':continue
        hist=list(map(int,r['depth_hist'].split()))
        require(len(hist)==15 and min(hist)>=0 and sum(hist)==int(r['rounds']),'histogram')
        depth=sum(k*v for k,v in enumerate(hist,1))
        require(depth==int(r['proposed']) and 0<=int(r['accepted'])<=depth,'proposals')
        expected=sum(v*(min(14,k) if a=='stepwise' else min(13,k-1)) for k,v in enumerate(hist,1))
        require(int(r['calls'])==expected and (a!='static5' or hist[4]==sum(hist)) and (a!='single104' or hist[0]==0),'decision count')
    require(len(groups)==896 and len(drift)==384,'paired coverage')
    for (m,d,u,t),z in groups.items():
        require(set(z)==set(ARMS),'incomplete quartet')
        require(t=='1' or (d=='MT' and t=='2'),'unexpected turn')
        if d=='MT':
            twin=groups[m,d,u,'2' if t=='1' else '1']['ar']
            require(twin['gpu']==z['ar']['gpu'] and twin['stratum']==z['ar']['stratum'],'MT pairing')
        for r in z.values():
            require(r['ref_ar']==z['ar']['job_id'] and all(r[k]==z['ar'][k] for k in ('input_tokens','output_tokens','stop','gpu','stratum')),'AR mismatch')
    for m in MODELS:
        for d in TASKS:
            require(len({u for mm,dd,u,t in groups if mm==m and dd==d})==N[d],'wrong counts '+m+d)
    return old+new,drift

def panel(rr,seed,B,cluster=False):
    def unit(r):
        u=r['unit']
        if cluster and u=='RB-00-2255':u='RB-00-0932'
        return r['stratum'],u
    keys=sorted({unit(r) for r in rr});idx={x:i for i,x in enumerate(keys)}
    v=np.zeros((len(keys),4,7))
    for r in rr:
        v[idx[unit(r)],ARMS.index(r['arm'])]+=[float(r[k] or 0) for k in
            ('decode_tokens','decode_seconds','rounds','calls','proposed','output_tokens','seconds')]
    require(np.all(v[:,:,0]==v[:,0:1,0]) and np.all(v[:,:,5]==v[:,0:1,5]),'input matching')
    summary=[]
    for a,(nt,s,n,c,p,ot,e) in zip(ARMS,v.sum(axis=0)):
        summary.append(dict(arm=a,requests=len(rr)//4,units=len(keys),decode_tokens=int(nt),decode_seconds=s,
            decode_tps=nt/s,e2e_tps=ot/e,rounds=int(n),depth=p/n if n else '',tokens_round=nt/n if n else '',
            ms_round=1000*s/n if n else '',calls_1k=1000*c/nt if n else ''))
    nt,s,n,c,p,ot,e=v.sum(axis=0)[1:].T
    values=np.log(np.stack([nt/n,s/n,c/nt,p/n,nt/s,ot/e],axis=1))
    rng=np.random.default_rng(seed)
    w=np.zeros((B,len(keys)))
    for st in sorted({k[0] for k in keys}):
        ix=[i for i,k in enumerate(keys) if k[0]==st]
        n=len(ix);w[:,ix]=rng.multinomial(n,np.full(n,1/n),size=B)
    # The within-unit token counts of all arms agree; the throughput ratio is the inverse time ratio.
    times=w@v[:,1:,1]
    require(np.all(times>0),'zero bootstrap decode time')
    return values,-np.log(times),summary

def analyze(data,B=BOOT):
    groups=defaultdict(list)
    for r in data:groups[r['model'],r['dataset'],r['gpu']].append(r)
    cells=[];detail=[];table=[];sensitivity=[]
    def effects(m,d,vals,bootstrap):
        out=[]
        for i,j in PAIRS:
            point=100*np.expm1(vals[i-1]-vals[j-1])
            require(np.isclose(1+point[4]/100,(1+point[0]/100)/(1+point[1]/100)),'output/time identity')
            samples=100*np.expm1(bootstrap[:,i-1]-bootstrap[:,j-1])
            lo,hi=np.quantile(samples,[.025,.975])
            r=dict(model=m,dataset=d,contrast=LABEL[i]+' / '+LABEL[j],**dict(zip(METRICS,point)),lo95=lo,hi95=hi)
            out.append(r)
        return out
    for m in MODELS:
        panels=[];alt=[]
        for d in TASKS:
            old=d in ('MT','GSM')
            cards=('0','1') if old else (str(MODELS.index(m)),)
            measures=[]
            for g in cards:
                rr=groups[m,d,g]
                v,b,s=panel(rr,{'MT':446,'GSM':448,'8K':452,'RB':4461,'AH':4462}[d]+(int(g) if old else 0),B)
                cells.extend(dict(model=m,dataset=d,hardware='4090D' if old else '4090',gpu=g,**row) for row in s)
                measures.append((v,b))
            means=tuple(np.mean(x,axis=0) for x in zip(*measures))
            panels.append(means)
            detail.extend(effects(m,d,*means))
            if d=='RB':
                vv,bb,_=panel(rr,4463,B,True);alt.append((vv,bb))
                sensitivity.extend(effects(m,'RB_cluster79',vv,bb))
            else:alt.append(means)
        def avg(ps):return tuple(np.mean(x,axis=0) for x in zip(*ps))
        table.extend(effects(m,'GM5',*avg(panels)))
        sensitivity.extend(effects(m,'GM5_cluster79',*avg(alt)))
        sensitivity.extend(effects(m,'new3_4090',*avg(panels[2:])))
        sensitivity.extend(effects(m,'old2_4090D',*avg(panels[:2])))
        for i,d in enumerate(TASKS):sensitivity.extend(effects(m,'without_'+d,*avg(panels[:i]+panels[i+1:])))
    return {'table2':table,'by_workload':detail,'by_gpu':cells,'sensitivity':sensitivity}
