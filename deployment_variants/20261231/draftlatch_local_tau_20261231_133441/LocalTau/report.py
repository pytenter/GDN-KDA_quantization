"""First pass ranks and separate, fixed-shortlist round. No pooling post-selection."""
from collections import defaultdict
import numpy as np
import suite as S
from suite import load,need,write,sha,tab,HERE
from staging import rd
from grid import BLOCKS, REF
import verify_points as V
TASKS=('MT','GSM','HE','8K','32K')
MODELS=('9B','4B')
B=50000
def lock_selection(root,screen,tag):
    ar={x['job_id']:x for x in screen if x['arm']=='ar'}
    need(len(screen)==S.STAGES['07_tau'] and len(ar)==256,'first pass coverage')
    pts=V.direct(screen,BLOCKS,ar)
    order=V.rank(pts);chosen=[t for t in order if t!=REF][:3]
    write(root/'shortlist.json',dict(panel=S.PANEL,run_tag=tag,ref=REF,candidates=chosen,
          source=sha(root/'07_tau/audited.json'),ranking=order,
          first_pass_pct={t:100*(pts['decode','Both','Mean',t]-1) for t in order}))
    return chosen
def compute(rows,blocks,ar,half,n=B):
    groups=defaultdict(list)
    for x in rows:
        if x['arm']=='single104':groups[x['gpu'],x['dataset']].append(x)
    arms=[(b,t)for b,v in blocks.items()for t in v]
    ts=sorted({t for b,t in arms})
    ix=[next(i for i,x in enumerate(arms) if x[1]==t) for t in ts]
    base=[arms.index((arms[i][0],REF)) for i in ix]
    def rel(t):return np.log(t[...,base]/t[...,ix])
    pct=lambda v:100*np.expm1(v)
    points=V.direct(rows,blocks,ar)
    tables=[];detail=[];total=np.zeros((n+1,2,2,len(ts)))
    per_gpu=np.zeros((2,len(ts)));tasks={}
    def record(d,log):
        for m,v in zip((*MODELS,'Both'),(log[:,0],log[:,1],log.mean(axis=1))):
            for ci,c in enumerate(('decode','e2e')):
                out=pct(v[:,ci]);lo,hi=np.quantile(out[1:],[.025,.975],axis=0)
                for i,t in enumerate(ts):
                    tables.append(dict(dataset=d,model=m,clock=c,tau=t,ref=REF,gain_pct=out[0,i],lo95_point_pct=lo[i],hi95_point_pct=hi[i]))
    for j,d in enumerate(TASKS):
        logs=np.zeros_like(total);w=.25 if j<3 else .125
        for g in '01':
            sub=groups[g,d]
            def unit(x):return (x['stratum'] if d in ('8K','32K')else d,x['unit'])
            units=sorted({unit(x)for x in sub});N=len(units)
            need(N==(8,16,16,8,8)[j]//(2 if half else 1),'card coverage')
            ids={p:i for i,p in enumerate(units)}
            sec=np.zeros((N,2,2,len(arms)));tokens=np.zeros_like(sec);seen=set();group=defaultdict(list)
            for x in sub:
                u=ids[unit(x)];m=MODELS.index(x['model']);a=arms.index((x['block'],x['tau']))
                z=(u,m,a,x['turn']);need(z not in seen,'duplicate timing')
                seen.add(z);group[m,a].append(x)
                t,b=float(x['decode_seconds']),float(x['seconds'])
                need(0<t<=b and np.isfinite(b),'invalid timing')
                sec[u,m,:,a]+=[t,b];tokens[u,m,:,a]+=[int(x['decode_tokens']),int(x['output_tokens'])]
            need(len(seen)==N*2*len(arms)*(1+(d=='MT')) and np.all(sec>0),'pairs')
            need(np.all(tokens>0) and np.all(tokens==tokens[:,:,:,:1]),'unpaired counts')
            rng=np.random.default_rng(446+2*j+int(g));weights=np.ones((n+1,N))
            for h in sorted({h for h,u in units}):
                idx=[i for i,(s,u) in enumerate(units)if s==h];k=len(idx)
                weights[1:,idx]=rng.multinomial(k,np.full(k,1/k),size=n)
            for start in range(0,n+1,2048):
                sl=slice(start,start+2048)
                t=(weights[sl]@sec.reshape(N,-1)).reshape(-1,2,2,len(arms))
                logs[sl]+=.5*rel(t)
            per_gpu[int(g)]+=w*rel(sec.sum(axis=0)[:,0,:]).mean(axis=0)
            for (m,a),sel in sorted(group.items()):
                nt=tokens[:,m,:,a].sum(axis=0);s=sec[:,m,:,a].sum(axis=0)
                su=lambda key:sum(int(x[key])for x in sel)
                need(su('rounds')>0,'missing rounds')
                detail.append(dict(model=MODELS[m],dataset=d,gpu=g,block=arms[a][0],tau=arms[a][1],units=N,
                    decode_tokens=int(nt[0]),decode_seconds=s[0],decode_tok_s=nt[0]/s[0],
                    output_tokens=int(nt[1]),seconds=s[1],e2e_tok_s=nt[1]/s[1],
                    mean_depth=su('proposed')/su('rounds'),calls_per_1k_decode=1000*su('calls')/nt[0]))
        record(d,logs);total+=logs*w;tasks[d]=logs[0,:,0,:].mean(axis=0)
    record('Mean',total)
    split=dict(gpu0=per_gpu[0],gpu1=per_gpu[1])
    bench={d:tasks[d]for d in TASKS[:3]}
    bench['SPEED']=.5*(tasks['8K']+tasks['32K'])
    for d in bench:split['without_'+d]=np.mean([v for k,v in bench.items()if k!=d],axis=0)
    v=total[:,:,0,:].mean(axis=1)
    err=V.check(points,tables)
    order=V.rank(points);best=ts.index(order[0])
    radius=float(np.quantile(np.ptp(v[1:]-v[0],axis=1),.95))
    top=np.isclose(v[1:],v[1:].max(axis=1,keepdims=True),rtol=0,atol=1e-12)
    freq=100*(top/top.sum(axis=1,keepdims=True)).mean(axis=0)
    ranks=[]
    for j,t in enumerate(order,1):
        i=ts.index(t);val=v[0,i];gap=val-v[0,best]
        lo,hi=np.quantile(pct(v[1:,i]),[.025,.975])
        a=radius if t!=REF else 0.;c=radius if i!=best else 0.
        ranks.append(dict(rank=j,tau=t,gain_pct=pct(val),lo95_point_pct=lo,hi95_point_pct=hi,
            lo95_family_pct=pct(val-a),hi95_family_pct=pct(val+a),vs_leader_pct=pct(gap),
            unresolved_vs_leader=int(gap+c>=-1e-12),bootstrap_top_pct=freq[i],gain9B_pct=pct(total[0,0,0,i]),
            gain4B_pct=pct(total[0,1,0,i]),e2e_pct=pct(total[0,:,1,i].mean()),
            **{k+'_pct':pct(y[i]) for k,y in split.items()}))
    return dict(ranking=ranks,comparison=tables,by_gpu=detail),err

def finish(root,score_only=False):
    import worker
    tag=sha(root/'identity.json');stamp=rd(root/'identity.json');site=rd(root/'site.json')
    need(rd(root/'QUEUE_AUDITED.json')==dict(n=S.TOTAL,run_tag=tag,stages=S.STAGES,selection=sha(root/'shortlist.json')),'incomplete')
    need(stamp['panel']==S.PANEL and stamp['plan']==site['plan']==S.DIGEST and site['devices']==stamp['devices'],'identity')
    need(sha(root/'site.json')==stamp['site'] and sha(HERE/'SHA256SUMS')==site['package'],'package')
    q=S.check();known={};chosen=None
    for ph in ['00_qual',*S.STAGES]:
        base=root/ph;files=[base/('gpu'+g+'.done.csv')for g in '01']
        plan=S.qualify(ph,q,chosen)
        need(rd(base/'audited.json')==dict(receipts={f.name:sha(f) for f in files},n=len(plan),run_tag=tag),'receipts')
        rows=sum((load(f) for f in files),[])
        for g in '01':
            part=[x for x in plan if x['gpu']==g]
            need(load(base/('gpu'+g+'.csv'))==part,'scheduled rows')
            if score_only:
                replay=worker.work(root,part,site,tag,allow=False)
                need(tab(replay)==files[int(g)].read_bytes(),'independent receipt check')
        S.audit(plan,rows,{} if ph=='00_qual' else known,stamp['devices'],tag)
        if ph=='07_tau':
            screen=rows;chosen=lock_selection(root,screen,tag)
    ar={x['job_id']:x for x in screen if x['arm']=='ar'}
    dest=root/'tables';dest.mkdir(exist_ok=True)
    fine=S.PANEL=='fast'
    blocks={'R':[REF,*chosen]}
    rst={};worst=0.
    for name,data,layout,half in [('screen',screen,BLOCKS,fine),('retest',rows,blocks,False)]:
        out,err=compute(data,layout,ar,half)
        for k,t in out.items():write(dest/(name+'_'+k+'.csv'),tab(t))
        worst=max(worst,err);rst[name]=out['ranking']
    by={k:{x['tau']:x['gain_pct']for x in ranks}for k,ranks in rst.items()}
    if fine:
        for name,flag in [('retest_seen',True),('retest_added',False)]:
            s=V.direct([x for x in rows if S.in_screen(x)==flag],blocks,ar)
            by[name]={t:100*(s['decode','Both','Mean',t]-1)for t in blocks['R']}
    write(dest/'passes.csv',tab([dict(tau=t,**{k+'_pct':grp[t]for k,grp in by.items()})for t in blocks['R']]))
    names=[f'{s}_{t}'for s in ('screen','retest')for t in ('ranking','comparison','by_gpu')]+['passes']
    write(dest/'SHA256SUMS',''.join(sha(dest/(s+'.csv'))+'  '+s+'.csv\n' for s in names).encode())
    leader=rst['retest'][0]['tau'];peak=rst['screen'][0]['tau']
    write(root/'ANALYZED.json',dict(run=tag,panel=S.PANEL,queue=S.TOTAL,qual=448,bootstrap=B,point_error_pct=worst,
          tables=sha(dest/'SHA256SUMS'),screen_peak=peak,candidates=chosen,retest_peak=leader,
          unresolved=[x['tau']for x in rst['retest']if x['unresolved_vs_leader']],
          edge_check=any(not .35<float(t)<.55 for t in [leader,peak])))
    print('Screen peak',peak,'retimed',blocks['R'],'development retest peak',leader)
    for x in rst['retest']:print('{rank} tau={tau} {gain_pct:+.4f}% vs 0.40'.format(**x))
    print('Inspect telemetry and agreement. Retest intervals are exploratory after selection. No default changed.')
