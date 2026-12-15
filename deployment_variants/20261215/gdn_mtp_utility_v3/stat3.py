"""Admission and analyses. All paired intervals resample prompt clusters."""
from prepare import read,file_hash,DATASETS
from pathlib import Path
from plan import write
from collections import defaultdict,Counter
from statistics import median
from audit3 import audit
import math,sys,csv,os,hashlib,random
import numpy as np
import itertools
R=Path('results')
def csvfile(file,rows):
    assert rows,file
    tmp=file.with_suffix('.draft')
    with open(tmp,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(file)
def pooled(rows):
    den=sum(a['decode_seconds'] for a in rows)
    return sum(a['decode_tokens'] for a in rows)/den
def div(a,b):return a/b if b else None
def by(sequence,*keys):
    sets=defaultdict(list)
    for r in sequence:sets[tuple(r[k] for k in keys)].append(r)
    return sets
def extract(v,d,i,meta):
    y={x:v[x] for x in ['group','key','method','repeat','input_sha256','input_tokens','output_tokens','output_sha256','first_tokens','decode_seconds','decode_tokens','seconds','ttft']}
    y.update(device=i,category=meta[v['key']]['category'],rid=v['rid'],source=d.name,finish=v['finish']['type'],eos=int(v['finish']['type']=='stop'),allocator_peak=v['torch_allocator'][0],tok_s=v['decode_tokens']/v['decode_seconds'])
    fields='rounds proposed accepted checks locks continues gap_sum short deep wasted wall_ns sync_ns switch_ns raw_committed verify_count non_emitting_rounds'.split()
    y.update({k:None for k in fields})
    if v['method']=='ar':return y
    r=read(d/'rounds'/(v['rid']+'.json'))
    acts=[a for t in r for a in t['actions']]
    y.update(rounds=len(r),proposed=v['proposed'],accepted=v['accepted'],checks=v['decisions'],locks=sum(t>0 for t in acts),continues=sum(t<0 for t in acts),gap_sum=sum(-a for a in acts if a<0),short=sum(a['k']<=2 for a in r),deep=sum(a['k']>7 for a in r),wasted=v['proposed']-v['accepted'],raw_committed=max(0,v['output_tokens']-1),verify_count=v['verify_count'],non_emitting_rounds=v['non_emitting_rounds'])
    for k in ('wall_ns','sync_ns','switch_ns'):y[k]=sum(t[k] for t in r)
    return y
def summary(rows):
    n=len(rows);S=lambda k:sum(a[k] or 0 for a in rows)
    a=dict(n=n,prompts=len(set(r['key'] for r in rows)),tok_s=pooled(rows),end_tok_s=div(S('output_tokens'),S('seconds')),ttft=S('ttft')/n,total_s=S('seconds')/n,output=S('output_tokens')/n,eos_pct=100*S('eos')/n,peak_alloc_MiB=max(r['allocator_peak'] for r in rows)/1048576)
    c=S('rounds');c1=S('locks')+S('continues')
    a.update(rounds=c or None,wall_ms=div(S('wall_ns')/1e6,c),k=div(S('proposed'),c),L=div(S('accepted'),c),N=div(S('raw_committed'),c),accept_rate=div(S('accepted'),S('proposed')),checks=div(S('checks'),c),interval=div(S('gap_sum'),S('continues')),LOCK=div(S('locks'),c1),CONTINUE=div(S('continues'),c1),short=div(S('short'),c),deep=div(S('deep'),c),waste=div(S('wasted'),c),sync_us=div(S('sync_ns')/1000,c),switch_us=div(S('switch_ns')/1000,c),empty=S('non_emitting_rounds') if c else None)
    return a
def compare(a,b,seed):
    assert len(a)==len(b)
    pairs=defaultdict(list)
    for x,y in zip(a,b):
        assert all(x[k]==y[k] for k in ('key','device','repeat','input_sha256'))
        pairs[x['key']].append((x['decode_tokens'],x['decode_seconds'],y['decode_tokens'],y['decode_seconds']))
    def ratio(arr):return (arr[...,0]*arr[...,3]/(arr[...,1]*arr[...,2])-1)*100
    d=np.array([np.sum(v,axis=0) for v in pairs.values()],float)
    v=ratio(d.sum(0));n=len(d)
    valid=(d[:,0]>0)&(d[:,2]>0);pp=ratio(d[valid])
    p=lo=hi=None
    if n>=2 and valid.sum()>=2:
        rng=np.random.default_rng(seed)
        dist=np.concatenate([ratio(d[rng.integers(n,size=(500,n))].sum(1)) for _ in range(20)])
        lo,hi=np.percentile(dist,[2.5,97.5]).tolist()
        # Two-sided paired exchangeability test on pooled token rates.
        q=d.sum(0);e=d[:,0:2]-d[:,2:4]
        shuffled=rng.integers(2,size=(10000,n))@e
        z=np.c_[q[:2]-shuffled,q[2:]+shuffled]
        p=float((1+(np.abs(np.log1p(ratio(z)*.01))>=abs(np.log1p(v*.01))-1e-12).sum())/10001)
    return dict(prompts=n,requests=len(a),candidate=pooled(a),baseline=pooled(b),delta_pct=v,lo=lo,hi=hi,median=float(np.median(pp)) if len(pp) else None,wins=int((pp>0).sum()),paired_valid=int(valid.sum()),p=p,holm=None)
def formal(scope):
    cfg=read(Path('fit/final-controller.json'))
    assert scope in ('core','extend')
    target=64 if scope=='core' else 96
    dest=Path('report')/scope;dest.mkdir(exist_ok=True,parents=True)
    meta=read(Path('panel/metadata.json'));rows=[];raw={};sources={}
    for task,s in read(Path('panel/tasks.json')).items():
        if s['mode']=='dev' or (s['mode']=='extend' and scope=='core'):continue
        for tag in ['ar-'+task,'online-'+task]:
            d=R/tag;p=audit(tag,task)
            assert p['controller']==file_hash(Path('fit/final-controller.json'))
            sources[tag]=file_hash(d/'verified.json')
            for rid in p['receipts']:
                v=read(d/'requests'/(rid+'.json'));raw[rid]=v['ids']
                rows.append(extract(v,d,p['device'],meta))
    csvfile(dest/'requests.csv',rows)
    index={(r['key'],r['method'],r['repeat']):r for r in rows}
    assert len(index)==len(rows)
    tables=[];pairs=[];diff=[];breakdown=[];main=[];details=[]
    for g in DATASETS:
        keys=sorted(k for k,x in meta.items() if x['group']==g and 16<=x['idx']<16+target)
        assert len(keys)==target
        methods=['ar']+cfg['methods'][g]
        names=cfg['chosen'][g]['aliases']
        for k in keys:
            for j in range(3):
                assert len({index[k,m,j]['device'] for m in methods})==1
            assert len({index[k,'ar',j]['device'] for j in range(3)})==2
        base=[index[k,'v3',r] for k in keys for r in range(3)]
        for m in methods:
            ref=[index[k,m,r] for k in keys for r in range(3)]
            tables.append(dict(group=g,method=m,**summary(ref)))
            for kind in ['repeat','device','category']:
                for (part,),sub in by(ref,kind).items():
                    breakdown.append(dict(group=g,method=m,dimension=kind,stratum=str(part),**summary(sub)))
            if m=='v3':continue
            subsets=defaultdict(list)
            for a,b in zip(base,ref):
                eq=a['output_sha256']==b['output_sha256']
                xx,yy=raw[a['rid']],raw[b['rid']]
                fork=None if eq else next((j+1 for j,(x,y) in enumerate(zip(xx,yy)) if x!=y),min(len(xx),len(yy))+1)
                diff.append(dict(group=g,method=m,key=a['key'],device=a['device'],repeat=a['repeat'],same=int(eq),first_difference=fork,v3_length=len(xx),other_length=len(yy),v3_stop=a['finish'],other_stop=b['finish'],v3_tok_s=a['tok_s'],other_tok_s=b['tok_s']))
                subsets['all'].append((a,b))
                if eq:subsets['same'].append((a,b))
                for h in ('device','repeat','category'):subsets[h+'-'+str(a[h])].append((a,b))
            for c,z in subsets.items():
                x,y=zip(*z)
                if not sum(v['decode_tokens'] for v in y) or not sum(v['decode_tokens'] for v in x):continue
                seed=int(hashlib.sha256((g+c).encode()).hexdigest()[:8],16)
                data=dict(group=g,method=m,subset=c,identical=sum(a['output_sha256']==b['output_sha256'] for a,b in z),**compare(x,y,seed))
                if c=='all' and m in {'dloop-full','svip-opt','v2',names['period'],names['static'],names['forced']}:main.append(data)
                pairs.append(data)
        assert len([x for x in rows if x['group']==g])==target*3*len(methods)
    prev=0
    for i,r in enumerate(sorted(main,key=lambda r:r['p'])):
        r['holm']=prev=max(prev,min(1.,(len(main)-i)*r['p']))
    for name,v in [('performance',tables),('paired',pairs),('strata',breakdown),('divergences',diff)]:
        csvfile(dest/(name+'.csv'),v)
    write(dest/'completion.json',dict(valid=len(rows),prompts=target,stage=scope,bootstrap=10000,holm_family=len(main),sha=sources,controller=file_hash(Path('fit/final-controller.json'))))
if __name__=='__main__':formal(sys.argv[1])
