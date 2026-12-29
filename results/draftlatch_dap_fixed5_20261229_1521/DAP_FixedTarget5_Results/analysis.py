"""CPU-only, read-only on the source run. Uses no model or inference libraries."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, csv, gzip, hashlib, json, math, sys, struct
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816',
      '4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
PANEL='fed000ab7256805534cccf4b7707eeee8b69044f3bdf602a00685f9e3c066fc1'
JOBS={'P1':'db7a2c79417237ceb7bb59c5da2b04de71463f0b883baf16c0048a65948a275d',
      'P0-1':'d8d2bfdaeaab3d0d9d67fab294453bc8be6dac7add244a8fc3dfb8e6cf74a848'}
ARCHIVE={'P1':('TAU40_P1_Results.zip','30e4a2fd9bf4b873ac83b17e5db8e986e823546fdec9606eddcc013c05c94a1b'),
         'P0-1':('P01_GPU0_Results.zip','157b0b92957042dfb2ada7f4dc03a4418f1862a1dce36f176a463534e766064d')}
SCORES='a02b25742639d7a18b4d27daa8880a70c0b888fe89b97ebe73eb08f757d6202f'
EXPECT={('9B','8K'):(5359,1596,1697,.959133,.075857),('9B','32K'):(5663,1599,1755,.926328,.098340),
        ('4B','8K'):(5245,1623,1701,.954597,.082699),('4B','32K'):(6384,2617,3019,.927710,.108399)}
NBOOT=10000
SEED=446
METHOD='linearTau11'

def require(cond, label):
    if not cond: raise ValueError(label)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def ih(ids):return digest(struct.pack('<%dI'%len(ids),*ids))
def read(p):return json.loads(p.read_bytes())
def csvread(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def canonical(x,compact=False):
    return (json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,
                       separators=(',',':') if compact else None)+('' if compact else '\n')).encode()
def writecsv(p, rows):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:.12f}' if math.isfinite(x) else 'NA'
        return x
    with p.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for row in rows:writer.writerow({k:fmt(v) for k,v in row.items()})
def infer(head,x):
    # Same operation order and dtypes as predictor.py (P1).
    z=np.clip((np.asarray(x,np.float32)-np.asarray(head['mu'],np.float32))/np.asarray(head['sd'],np.float32),-12,12)
    for i,(w,b) in enumerate(head['layers']):
        z=(np.maximum(z,0) if i else z)@np.asarray(w,np.float32)+np.asarray(b,np.float32)
    y=1/(1+np.exp(-np.clip(z,-60,60)))
    return np.minimum.accumulate(y,axis=-1)

def predict(rule,X,reference=None):
    require(rule['feature']=='F1b' and rule['schedule']==list(range(1,15)) and
            rule['p12_tau']==.4 and not rule['steps'],'rule binding')
    require(set(rule['heads'])=={str(i) for i in range(1,15)},'head count')
    fixed=[]; decisions=[]; exact=[]; signals=[]
    for m in range(1,5):
        h=rule['heads'][str(m)]
        require(len(h['mu'])==len(h['sd'])==m and min(h['sd'])>0,'standardization')
        part=X[:,:m].copy()
        p=infer(h,part)
        require(p.shape==(len(X),15) and p.dtype==np.float32 and np.isfinite(p).all()
                and (np.diff(p,axis=1)<=0).all(),'FP32 survival curve')
        if reference is not None:
            require(np.array_equal(p,reference(h,part)),'historical predictor mismatch')
        # Mutate the entire unseen suffix and rerun, not the label or context.
        alt=X.copy();alt[:,m:]=np.nan
        require(np.array_equal(p,infer(h,alt[:,:m])),'future leakage')
        fixed.append(p[:,4].copy())
        signals.append(p[:,m+1].copy())
        if m<=3:
            decisions.append(p[:,m+1]>np.float32(.4))
            margin=np.cumsum(p[:,m:]-np.float32(.4),axis=1,dtype=np.float32)
            best=np.argmax(np.column_stack((np.zeros(len(p),dtype=np.float32),margin)),axis=1)
            exact.append(best>=2)
    reach=np.logical_and.reduce(decisions)
    require(np.array_equal(reach,np.logical_and.reduce(exact)),'OLS vs FP32 scan mismatch')
    return np.stack(fixed,axis=1),reach,np.stack(signals,axis=1)

def historic_predictor(path):
    # Read only the three functions, never run a fit function or import the engine.
    import ast
    require(sha(path)=='b9735bfada49924426dc00e54eef394c735f21360ab5f3005e888a308ddde24f','predictor.py pin')
    funcs=[f for f in ast.parse(path.read_bytes()).body if isinstance(f,ast.FunctionDef)
           and f.name in ('sigmoid','scale','infer')]
    require(len(funcs)==3,'infer definitions')
    scope={'np':np}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),'predictor.py','exec'),scope)
    return scope['infer']

def original_scores(p):
    require(sha(p)==SCORES,'public score SHA')
    records={}
    with gzip.open(p,'rt',encoding='utf8',newline='') as f:
        for x in csv.DictReader(f):
            m=int(x['m'])
            if m>4:continue
            require(int(x['j'])==m+2,'published j')
            key=x['model'],x['dataset'],int(x['gpu']),int(x['point']),m
            require(key not in records,'published duplicates')
            records[key]=(x['unit'],int(x['hit']),float(x['FULL40']))
    return records

def source(root,tag):
    p1=tag=='P1';done=read(root/'DONE.json');proto=read(root/'protocol.json')
    require(done['verified'] and done['collection' if p1 else 'force']==64,'batch completion')
    zipname,expected=ARCHIVE[tag]
    require(done['results' if p1 else 'zip_sha256']==expected and sha(root/zipname)==expected,'source archive')
    require(sha(root/'panel.csv')==PANEL and sha(root/'jobs.csv')==JOBS[tag],'frozen panel or plan')
    if not p1:require(proto['jobs']==JOBS[tag] and proto['panel']==PANEL and proto['max_k']==15,'P01 manifest')
    panel=csvread(root/'panel.csv')
    # Original P1 report.py masks spec.panel() order, not file row numbers.
    panel.sort(key=lambda r:(int(r['gpu']),['8K','32K'].index(r['dataset']),
                   ['high','low'].index(r['stratum']),digest(('446|cost|'+r['unit']).encode())))
    keys={r['unit']:(f'D{i:02}',r) for i,r in enumerate(panel,1)}
    require(len(keys)==len(panel)==32,'panel cardinality')
    alljobs=[r for r in csvread(root/'jobs.csv') if r['stage']==('collect' if p1 else 'force')]
    require(len(alljobs)==64 and all(r['method']=='force15' and int(r['rep'])==0 for r in alljobs),'jobs')
    return keys,alljobs,proto

def load_model(root,tag,model,pan,alljobs,proto,r2):
    p1=tag=='P1';w=root/'deploy'/model
    require(sha(w/'frozen.json')==PINS[model],'frozen hash')
    cfg=read(w/'frozen.json')
    require(cfg['cap']==15,'cap')
    if r2:require(sha(r2/'deploy/P2'/model/'frozen.json')==PINS[model],'R2 binding')
    alltraces=[];inventory=[];traces=[];fits=[]
    if p1:
        require(sha(w/'sealed.json')==proto['seals'][model],'deployment seal')
        seal=read(w/'sealed.json')
        for f in ('frozen.json','input-tokens.json','src/online3.py'):
            require(sha(w/f)==seal[f],'frozen runtime')
    else:
        require(proto['models'][model]['frozen']==PINS[model] and
                proto['models'][model]['tokens']==sha(w/'input-tokens.json'),'P01 pins')
    toks=read(w/'input-tokens.json')
    for gpu in range(2 if p1 else 1):
        lab='collect'+str(gpu) if p1 else 'force'
        d=w/'out'/lab; ar=w/'out'/('baseAR'+str(gpu) if p1 else 'AR')
        jobs=[j for j in alljobs if j['model']==model and int(j['gpu'])==gpu]
        nreq=16 if p1 else 32
        require(len(jobs)==nreq,'shard size')
        meta=read(d/'manifest.json')
        require(meta['controller']==sha(d/'controller.json') and read(d/'controller.json')==cfg,'controller')
        require(meta['cap']==4096 and meta['kmax']==15 and meta['ring']==32 and meta['sglang']=='0.5.19'
                and meta['natural_stop'] and meta['seed']==1 and meta['schedule']==lab and
                meta['p0']==dict(fix='aligned2',stage='m1formal',device=gpu),'engine')
        require(meta['code_sha256']==sha(w/'src/online3.py') and
                meta['protocol']==(w/'plans'/(lab+'.sha')).read_text().strip(),'protocol')
        require(read(d/'complete.json')==dict(passed=True,suite='online',requests=nreq),'incomplete')
        graphs=read(d/'graphs.json')
        require(graphs['target_split_count']==graphs['draft_extend_split_count']==32 and
                graphs['real_and_graph_batch']==1,'graph')
        if p1:
            ft=read(w/f'fit{gpu}.json');fits.append(ft)
            require(ft['config']==sha(w/f'cf{gpu}.json') and ft['eval_gpu']==gpu,'CF integrity')
            cf=read(w/f'cf{gpu}.json')
            for g in ('speed8','speed32'):
                require(cf['live'][g][METHOD]==cfg['live'][g][METHOD],'FULL40 in CF')
            require(read(root/'checks'/f'{model}-{lab}.json')['passed'],'stage receipt')
        def fname(j):return 'early:speed'+j['dataset'][:-1]+':'+j['unit']+':force15:0.json'
        wanted={fname(j) for j in jobs}
        actual={p.name for p in (d/'requests').glob('*.json')}
        rounds={p.name for p in (d/'rounds').glob('*.json')}
        warm={f'early:{g}:{a}{g}:force15:0.json' for g in ['speed8','speed32'] for a in ('warm-','warm-long-')}
        require(actual==wanted and rounds==wanted|warm and not list(d.glob('*.divergence.json')),'file coverage')
        trace=[];proof=[];count=Counter()
        for j in jobs:
            fn=fname(j);key=j['unit'];mask,pr=pan[key]
            require((pr['stratum'],pr['dataset'])==(j['stratum'],j['dataset']) and
                    (not p1 or pr['gpu']==j['gpu']),'stratum')
            xf=d/'requests'/fn;rf=d/'rounds'/fn
            x=read(xf);rs=read(rf)
            proof.append((j['job_id'],sha(xf),x['rounds_sha256']))
            ref=read(ar/'requests'/fn.replace(':force15:',':ar:'))
            require(x['assignment']==({k:int(v) if k in ('gpu','rep','cap') else v for k,v in j.items()} if p1 else j)
                    and x['job_id']==j['job_id'] and x['key']==key and x['method']=='force15' and x['rid']==fn[:-5]
                    and x['limit']==4096 and x['protocol']==meta['protocol'] and x['protocol_sha']==sha(root/'protocol.json'),
                    'assignment or protocol')
            require(x['input_sha256']==ref['input_sha256']==ih(toks[key]['input_ids'])==toks[key]['input_sha256']
                    and x['input_tokens']==len(toks[key]['input_ids']),'input identity')
            require(x['ids']==ref['ids'] and x['output_sha256']==ref['output_sha256']==ih(x['ids'])
                    and x['finish']==ref['finish'] and x['output_tokens']==ref['output_tokens']==len(x['ids']),'AR match')
            require(x['rounds_sha256']==sha(rf) and len(rs)==x['rounds'] and
                    x['verify_count']==len(rs)+x['non_emitting_rounds'],'round digest')
            pos=1;num=x['output_tokens'];count['outputs']+=num;count['requests']+=1
            require(1<=num<=4096 and x['finish']['type'] in ('length','stop'),'termination')
            for row in rs:
                ell=row['accepted'];before=row['before'];delta=row['after']-before
                require(row['rid']==fn[:-5] and row['method']=='force15' and row['key']==key and
                        row['graph'] and row['verify_width']==16 and row['k']==15 and type(ell)==int and
                        0<=ell<=15 and row['draft_graph_steps']==14,'force15')
                require(before==pos and 1<=delta<=ell+1 and (delta==ell+1 or row['after']==num),'continuity')
                pos=row['after'];count['rounds']+=1
                c=row['c14' if p1 else 'p1b']
                require(len(c)==(14 if p1 else 15) and all(math.isfinite(v) and 0<=v<=1 for v in c),'confidence')
                count['values']+=len(c)
                if p1:require(not row['decisions'] and not row['actions'],'forced policy')
                if num-before<=16:
                    count['tail']+=1
                    continue
                require(delta==ell+1,'eligible position')
                trace.append((key,j['dataset'],before,c[:14],ell))
                alltraces.append((gpu,mask,j['dataset'],pr['stratum'],before,c[:14],ell,
                                  None if p1 else row['side_k']))
                count['eligible']+=1;count['positive']+=int(ell>=5)
            require(pos==num and x['accepted']==sum(r['accepted'] for r in rs) and x['proposed']==15*len(rs),'totals')
        if not p1:
            done=read(root/'checks'/f'{model}_force.json')
            require(done['verified'] and done['ledger']==digest(canonical(proof,True)) and
                    done['manifest']==sha(d/'manifest.json'),'force ledger')
        inventory.append(dict(batch=tag,model=model,shard=lab,field='c14' if p1 else 'p1b',
                              warm_excluded=len(warm),frozen_sha256=PINS[model],
                              cf_fit='verified' if p1 else 'not_applicable',**count))
        traces.append(trace)
    if p1:
        for i in (0,1):
            t=fits[i]
            require(t['eval_sha']==digest(canonical(traces[i])) and t['trace_sha']==digest(canonical(traces[1-i]))
                    and t['test_samples']==len(traces[i]) and t['samples']==len(traces[1-i]),'historical trace')
    return cfg,alltraces,inventory


def auc(y,p):
    # Independent Mann-Whitney calculation with average ranks in each tie.
    positive=int(y.sum());negative=len(y)-positive
    if not positive or not negative:return float('nan')
    order=np.argsort(p,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    ends=np.r_[starts[1:],len(y)]
    twice=(np.add.reduceat(y[order].astype(np.int64),starts)@(starts+ends+1))
    return (twice-positive*(positive+1))/(2*positive*negative)

def direct(y,p):
    if not len(y):return np.full(4,np.nan),np.full(4,np.nan)
    return (np.array([auc(y,col) for col in p.T]),
            np.array([math.fsum((float(v)-int(t))**2 for v,t in zip(col,y))/len(y) for col in p.T]))

def weightmatrix(pan,ds,tag):
    keys=sorted([(a,int(pr['gpu']) if tag=='P1' else 0,pr['stratum']) for a,pr in pan.values() if pr['dataset']==ds])
    require(len(keys)==16,'requests')
    # Fresh, deterministic stream for each cell. Keep depths and subsets together.
    rng=np.random.Generator(np.random.PCG64(SEED))
    w=np.zeros((NBOOT+1,len(keys)),np.float64);w[0,:]=1
    groups=defaultdict(list)
    for i,(_,g,s) in enumerate(keys):groups[g,s].append(i)
    for _,ix in sorted(groups.items()):
        n=len(ix)
        w[1:,ix]=rng.multinomial(n,[1/n]*n,size=NBOOT)
        require(np.all(w[:,ix].sum(1)==n),'strata weights')
    return keys,w

def strat_metrics(y,p,ix,w):
    # M[a,b] counts positive-negative orderings across two requests. Multiplicity
    # w[a]*w[b] exactly accounts for repeats, ties and pairs inside a request.
    require(y.dtype==bool and p.shape==(len(y),4),'metric inputs')
    n=w.shape[1];one=np.bincount(ix[y],minlength=n);zero=np.bincount(ix[~y],minlength=n)
    den=(w@one)*(w@zero);num=w@(one+zero)
    out_auc=[];out_brier=[]
    for col in p.T:
        mat=np.zeros((n,n))
        for b in range(n):
            neg_sorted=np.sort(col[(ix==b)&~y])
            v=col[y]
            amt=(np.searchsorted(neg_sorted,v,'left')+np.searchsorted(neg_sorted,v,'right'))*.5
            mat[:,b]=np.bincount(ix[y],weights=amt,minlength=n)
        sse=np.bincount(ix,weights=(col-y.astype(np.float64))**2,minlength=n)
        with np.errstate(divide='ignore',invalid='ignore'):
            out_auc.append(np.sum((w@mat)*w,axis=1)/den)
            out_brier.append(w@sse/num)
    return np.column_stack(out_auc),np.column_stack(out_brier)

def ci(z):
    good=z[np.isfinite(z)]
    return (*np.quantile(good,[.025,.975],method='linear'),len(good)) if len(good) else (math.nan,math.nan,0)

def group_stats(prefix,y,p,idx,keys,w,output):
    A,B=strat_metrics(y,p,idx,w)
    for j in (0,1,71,2005,9999):
        # Explicitly repeat all rounds belonging to each resampled request.
        rid=np.repeat(np.arange(len(y)),w[j,idx].astype(int))
        directA,directB=direct(y[rid],p[rid])
        for a,b in [(directA,A[j]),(directB,B[j])]:
            require(np.allclose(a,b,rtol=0,atol=2e-13,equal_nan=True),'rank/bootstrap replication')
    base=dict(**prefix,N=len(y),positive=int(y.sum()),requests=16)
    # Optional public sufficient statistics: no per-round probabilities. Compute
    # pairwise concordance in the reverse direction to the main estimator.
    for depth,col in enumerate(p.T,1):
        for i,(ident,_,_) in enumerate(keys):
            sel=idx==i
            pos=np.sort(col[sel & y])
            others=col[~y]
            twice=2*len(pos)-np.searchsorted(pos,others,'right')-np.searchsorted(pos,others,'left')
            sums=np.bincount(idx[~y],weights=twice,minlength=len(keys))
            require(np.all(sums==sums.astype(int)),'concordance counts')
            sse=math.fsum((float(p0)-int(t))**2 for p0,t in zip(col[sel],y[sel]))
            output['sufficient'].append(dict(**prefix,depth=depth,prompt=ident,N=int(sel.sum()),
                   positive=len(pos),SSE=format(sse,'.17g'),
                   **{f'U2_{j+1:02d}':int(z) for j,z in enumerate(sums)}))
    counts=[Counter(),Counter()]
    def record(pred,dev):
        return {**{f'm{m+1}':v for m,v in enumerate(pred)},'delta14':dev*(pred[3]-pred[0]),
                **{f'delta{m}{m+1}':dev*(pred[m]-pred[m-1]) for m in (1,2,3)}}
    for i,(ident,gpu,stratum) in enumerate(keys):
        sel=idx==i;v=y[sel];a,b=direct(v,p[sel])
        detail=dict(**prefix,prompt=ident,card=gpu,entropy=stratum,N=len(v),positive=int(v.sum()),
                    note='empty' if not len(v) else ('one_class' if v.min()==v.max() else 'both'))
        for k,(metric,vec,sign) in enumerate([('auroc',a,1),('brier',b,-1)]):
            r=record(vec,sign)
            diff=r['delta14']
            state=('na' if not math.isfinite(diff) else 'improved' if diff>0 else 'declined' if diff<0 else 'tied')
            counts[k][state]+=1
            detail.update({metric+'_'+name:val for name,val in r.items()})
            detail[metric+'_direction']=state
        output['per_prompt'].append(detail)
    boot=dict(**base,draws=NBOOT,seed=SEED,strata='card x entropy' if base['source']=='P1' else 'entropy')
    for num,(metric,vec,sign) in enumerate([('auroc',A,1),('brier',B,-1)]):
        val=record(vec[0],sign)
        row=dict(**base,**val)
        if base['scope']=='all':output[metric].append(row)
        else:output['reachable_depth4'].append({**row,'metric':metric})
        for i,j in [(0,3),(0,1),(1,2),(2,3)]:
            step=f'{i+1}{j+1}'; diff=sign*(vec[:,j]-vec[:,i])
            lo,hi,valid=ci(diff[1:])
            boot.update({f'{metric}_{step}_{t}':x for t,x in zip(['change','low','high','valid'],[diff[0],lo,hi,valid])})
        for label in ('improved','tied','declined','na'):
            boot[metric+'_'+label]=counts[num][label]
    output['bootstrap'].append(boot)
    return A[0],B[0]

def selftest():
    rng=np.random.default_rng(SEED)
    for i in range(3):
        y=np.array([0,1,1,0,1,0,0,0,1,1],bool)
        if i==2:y[:]=False
        p=rng.integers(0,5,(10,4))/4.
        if i==1:p[:]=.5
        ix=np.arange(10)%4
        w=np.array([[1,1,1,1],[0,2,0,2],[0,0,0,4]],dtype=float)
        a,b=strat_metrics(y,p,ix,w)
        for j in range(len(w)):
            ids=np.repeat(np.arange(len(y)),w[j,ix].astype(int))
            aa,bb=direct(y[ids],p[ids])
            require(np.allclose(a[j],aa,equal_nan=True) and np.allclose(b[j],bb),'tie/one-class test')
    h={'mu':[0,0],'sd':[1,1],'layers':[[[[1]*15,[0]*15],[0]*15]]}
    x=infer(h,np.array([[100,0],[12,0],[-100,0],[-12,0]]))
    require(x[0,4]==x[1,4] and x[2,4]==x[3,4],'clip test')
    print('PASS CPU: tied scores, degenerate labels, duplicated requests, clipping',flush=True)

def run(args):
    tag=args.source;root=args.run.resolve();dest=args.out.resolve()
    require(not dest.is_relative_to(root) and not dest.exists(),'use an unused directory outside the old run')
    pan,jobs,proto=source(root,tag)
    scores=None
    if tag=='P1':
        scores=original_scores(args.scores or (root/'TAU40_P1_Results/scores.csv.gz'))
        require(len(scores)==22651*4,'published count')
    ref=historic_predictor(args.predictor) if args.predictor else None
    outputs=defaultdict(list)
    val=dict(source=tag,model_hashes=PINS,panel_sha256=PANEL,jobs_sha256=JOBS[tag],protocol_sha256=sha(root/'protocol.json'),
             archive_sha256=ARCHIVE[tag][1],reference_function_equal=ref is not None,suffix_nan_invariance=True,
             original_scores_sha256=SCORES if scores is not None else None,r2_matched=bool(args.r2),
             numpy=np.__version__,python=sys.version.split()[0],bootstrap=NBOOT,seed=SEED,device='cpu',cells=[])
    for model in PINS:
        cfg,t,inv=load_model(root,tag,model,pan,jobs,proto,args.r2)
        outputs['data_inventory'].extend(inv)
        for ds in ('8K','32K'):
            info={'source':tag,'model':model,'context':ds}
            keys,w=weightmatrix(pan,ds,tag);mapping={u:i for i,(u,_,_) in enumerate(keys)}
            rule=cfg['live']['speed'+ds[:-1]][METHOD]
            rows=[];P=[];reaches=[];max_abs=0.;m3_abs=0.;side_diff=0;checked=0
            for card in (0,1) if tag=='P1' else (0,):
                part=[r for r in t if r[0]==card and r[2]==ds]
                X=np.asarray([r[5] for r in part],np.float64)
                fixed,reach,signals=predict(rule,X,ref)
                if scores is not None:
                    for n,r in enumerate(part):
                        for m in range(1,5):
                            u,y,pub=scores.pop((model,ds,card,n,m))
                            require((u,y)==(r[1],int(r[6]>=m+2)),'public identity')
                            dif=abs(pub-float(signals[n,m-1]))
                            max_abs=max(max_abs,dif);checked+=1
                            if m==3:m3_abs=max(m3_abs,dif)
                    require(max_abs<=1e-6,'historical FULL40 prediction drift')
                else:
                    side_diff+=sum(int(r[7]>=5)!=int(keep) for r,keep in zip(part,reach))
                rows.extend(part);P.append(fixed);reaches.append(reach)
            P=np.concatenate(P).astype(np.float64);reach=np.concatenate(reaches)
            idx=np.array([mapping[r[1]] for r in rows]);y=np.array([r[6]>=5 for r in rows],bool)
            require(len({(r[1],r[4]) for r in rows})==len(rows),'duplicated points')
            n,pos,n4,a,b=EXPECT[model,ds]
            allA,allB=group_stats(dict(**info,scope='all'),y,P,idx,keys,w,outputs)
            group_stats(dict(**info,scope='reach4'),y[reach],P[reach],idx[reach],keys,w,outputs)
            ok=(len(rows),int(y.sum()),int(reach.sum()))==(n,pos,n4)
            match=bool(abs(allA[2]-a)<=.00000051 and abs(allB[2]-b)<=.00000051)
            if tag=='P1':require(ok and match,'P1 reference disagreement')
            # Only aggregate verification digests leave the private directory.
            pairs=sorted(range(len(rows)),key=lambda i:(idx[i],rows[i][4]))
            def h(kind):
                d=hashlib.sha256()
                for i in pairs:
                    r=rows[i];d.update(struct.pack('<III',int(idx[i]),r[4],r[6]))
                    if kind=='feature':d.update(np.asarray(r[5],'<f4').tobytes())
                    if kind=='pred':d.update(np.asarray(P[i],'<f4').tobytes())
                    if kind=='reach':d.update(bytes([int(reach[i])]))
                return d.hexdigest()
            val['cells'].append(dict(**info,N=len(rows),positive=int(y.sum()),reachable=int(reach.sum()),
                    reachable_positive=int(y[reach].sum()),counts_match=ok,m3_auroc=float(allA[2]),m3_brier=float(allB[2]),
                    m3_auroc_reference=a,m3_brier_reference=b,m3_validated=match,public_pairs=checked,
                    max_abs_vs_scores=max_abs if checked else None,m3_max_abs_vs_scores=m3_abs if checked else None,
                    force_side_depth_mismatches=side_diff if tag!='P1' else None,
                    comparison={k:h(k) for k in ('label','feature','pred','reach')}))
            print(tag,model,ds,'N/pos/reach',len(y),y.sum(),reach.sum(),'A',allA.round(6),'B',allB.round(6),
                  'published_max',max_abs,'side',side_diff,flush=True)
    require(not scores,'unmatched scores')
    val['verified']=True
    dest.mkdir(mode=0o700,parents=True)
    for f,rows in outputs.items():writecsv(dest/(f+'.csv'),rows)
    (dest/'validation.json').write_text(json.dumps(val,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('PASS',tag,len(outputs['per_prompt']),'prompt x subset rows',flush=True)

if __name__=='__main__':
    os.umask(0o077)
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument('--selftest',action='store_true')
    opt.add_argument('--source',choices=['P1','P0-1'])
    for a in ('run','out','r2','scores','predictor'):opt.add_argument('--'+a,type=Path)
    args=opt.parse_args()
    selftest()
    if not args.selftest:
        if not (args.source and args.run and args.out):opt.error('need --source, --run and --out')
        run(args)

