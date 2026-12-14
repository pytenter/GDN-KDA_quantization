"""Report branch throughput weighted by observed commits on matched states only."""
from collections import defaultdict
from pathlib import Path
import numpy as np,sys
from plan import write
from prepare import read,ids_hash
from scan_analysis import csvout
from online_early import FORMAL
from statistics_early import cluster,pack,interval

def cross(root):
    src=root/'results/cross'
    out=root/'cross-analysis'
    out.mkdir(exist_ok=True)
    groups=defaultdict(list);prefixes=[];missing=[];details=[]
    for f in sorted((src/'requests').glob('*.json')):
        req=read(f);g=req['group'];source=req['method']
        v=read(src/'cross'/f.name)
        for pos in set(v['planned'])-set(v['compared']):missing.append(dict(rid=req['rid'],position=pos))
        for item in v['rows']:
            frames={(x['method'],x['repeat']):x for x in item['rows']}
            assert len(frames)==len(item['rows'])==3*len(FORMAL)
            assert all(1<=len(y['output'])<=y['k']+1<=8 and y['wall_ns']>0 for y in item['rows'])
            stable=all(frames[n,0]['output']==frames[n,k]['output'] and frames[n,0]['k']==frames[n,k]['k'] for n in FORMAL for k in [1,2])
            ref=frames[source,0]['output']
            real=req['ids'][item['position']:item['position']+len(ref)]
            agree=real==ref
            prefixes.append(dict(group=g,key=req['key'],source=source,prefix=item['prefix'],position=item['position'],
                   previous_same=item['archived_exact'],same_output=agree,stable=stable))
            for method in FORMAL:
                reps=[frames[method,r] for r in [0,1,2]]
                for v0 in reps:
                    details.append(dict(group=g,source=source,key=req['key'],prefix=item['prefix'],stable=stable,original=item['archived_exact'],**v0))
                for scope,keep in [('all',True),('original-stable',item['archived_exact'] and stable and agree),
                       ('same-as-utility',stable and reps[0]['output']==frames['utility',0]['output'])]:
                    if keep:
                        groups[g,source,scope,method].append((req['key'],sum(len(z['output']) for z in reps),sum(z['wall_ns'] for z in reps)*1e-9,
                                            sum(len(frames['utility',r]['output']) for r in range(3)),
                                            sum(frames['utility',r]['wall_ns'] for r in range(3))*1e-9))
    table=[]
    for (g,src0,scope,m),v in sorted(groups.items()):
        key=np.array([r[0] for r in v])
        w,i=cluster(key)
        draw=lambda j:w@pack(np.array([r[j] for r in v]),i,w.shape[1])
        x=draw(1)/draw(2);u=draw(3)/draw(4);ratio=u/x
        ci=interval(ratio[1:]) if w.shape[1]>=5 else [None,None]
        table.append(dict(group=g,source=src0,scope=scope,method=m,n=len(v),prompts=w.shape[1],tok_s=x[0],
              commits=draw(1)[0]/(3*len(v)),ms=draw(2)[0]*1e3/(3*len(v)),utility_ratio=ratio[0],low=ci[0],high=ci[1]))
    for name,items in [('matrix',table),('raw',details),('prefixes',prefixes),('missing',missing)]:
        csvout(out/(name+'.csv'),items)
    write(out/'status.json',dict(n=len(prefixes),missed=len(missing),original=sum(x['previous_same'] for x in prefixes),
        stable=sum(x['stable'] for x in prefixes),source_equivalent=sum(x['same_output'] for x in prefixes)))

def scanall(root):
    rows=[];choices=[];dist=[]
    out=root/'analysis';out.mkdir(exist_ok=True)
    for w in [16,32]:
        d=root/'results'/f'scan-{w}'
        if not (d/'plan.json').exists():continue
        pool=defaultdict(list)
        for p in read(d/'plan.json'):
            f=d/'prefixes'/(p['key']+'.json')
            if not (d/'receipts'/f.name).is_file():continue
            pts=read(f)
            for item in pts:
                group=p['group'];z=sorted(item['rows'],key=lambda x:(x['k'],x['repeat']))
                a=z[::3];c=a[-1]['candidates']
                end=p['archived_output_tokens']-item['position']
                boundary=end<16 or any(t in (248044,248046) for v in z for t in v['raw_output'])
                stable=all(v['raw_output']==a[v['k']-1]['raw_output'] and v['candidates']==a[v['k']-1]['candidates'] for v in z)
                nested=all(v['candidates']==c[:v['k']+1] for v in z)
                monotone=all(x['accepted']<=y['accepted'] for x,y in zip(a,a[1:]))
                disputes=[v for v in z if v['raw_output']!=v['reference_raw_output']]
                ok=not boundary and stable and nested and monotone and not disputes
                for v in disputes:
                    xx=v['raw_output'];yy=v['reference_raw_output']
                    choices.append(dict(ring=w,group=group,key=p['key'],prefix=item['hash'],position=item['position'],
                        depth=v['k'],repeat=v['repeat'],candidate=v['candidates'],actual=xx,uniform_ref=yy,
                        first_difference=next((j+1 for j,(x,y) in enumerate(zip(xx,yy)) if x!=y),min(len(xx),len(yy))+1),
                        stable=stable,nested=nested,monotone=monotone,boundary=boundary))
                dist.append(dict(group=group,key=p['key'],ring=w,prefix=item['hash'],position=item['position'],remain=end,
                    progress=item['position']/p['archived_output_tokens'],p123=np.prod([t[0] for t in item['metrics'][:3]]),
                    guard=item['physical_ring'][2],strict=ok,nested=nested,stable=stable,monotone=monotone,
                    disputes=len(disputes),boundary=boundary))
                for v in z:
                    for scope,yes in [('all',True),('strict',ok)]:
                        if yes:pool[group,scope,v['k']].append((len(v['raw_output']),len(v['reference_raw_output']),v['wall_ns']*1e-9))
        for (g,s,k),v in sorted(pool.items()):
            n,a,t=np.asarray(v).sum(0)
            rows.append(dict(ring=w,group=g,scope=s,k=k,prefixes=len(v)//3,repeats=len(v),seconds=t,
                submitted=int(n),uniform_ref=int(a),actual_tps=n/t,reference_tps=a/t,wall_ms=t*1000/len(v)))
    csvout(out/'3-all-vs-strict.csv',rows);csvout(out/'disagreements.csv',choices);csvout(out/'sample-distribution.csv',dist)

def costs(root,M):
    src=root/'results'/f'diagnose-{M}'
    out=root/'online'/f'k{M}';out.mkdir(parents=True,exist_ok=True)
    table=[];c=[]
    for f in sorted((src/'requests').glob('*.json')):
        item=read(f)
        rows=read(src/'rounds'/f.name)
        if item['method']=='utility':
            # Exclude the single calibration invocation from stage timings.
            rows=rows[1:]
        for ix,a in enumerate(rows):
            spans=defaultdict(float)
            for v in a['timeline']:spans[v['stage']]+=v['end_ms']-v['start_ms']
            table.append(dict(method=item['method'],group=item['group'],key=item['key'],round=ix,
                 gpu_ms=a['gpu_interval_ms'],draft_ms=spans['draft_total']+spans['draft_graph'],
                 extend_ms=spans['draft_extend'],verify_ms=spans['target_verify'],steps=a['draft_graph_steps'],
                 predict_ms=spans['predict'],observation_ms=spans['feature'],host_read_ms=a['sync_ns']*1e-6,
                 switch_ms=a['switch_ns']*1e-6,commits=a['after']-a['before'],checks=len(a['decisions'])))
    for path in sorted((src/'costs').glob('*.json')):
        doc=read(path)
        c.extend(dict(group=doc['group'],**r) for r in doc['checks'])
    csvout(out/'profile-diagnostic.csv',table)
    csvout(out/'check-microbench.csv',c)

if __name__=='__main__':
    root=Path(sys.argv[1])
    scanall(root)
    if (root/'results/cross/complete.json').exists():cross(root)
    for m in (7,15):
        if (root/f'results/diagnose-{m}/complete.json').exists():costs(root,m)
