"""Check all paired outputs, reconstruct clocks and actions, then compute stratified intervals."""
from __future__ import annotations
from plan import *
import numpy as np, math, gzip,sys
B=50000
def validate_records(rows,scope,run,protocol):
    plan=[j for j in csvread(PACK/'jobs.csv') if j['scope']==scope]
    panel={r['unit']:r for r in csvread(PACK/'panel.csv')}
    need(len(rows)==COUNTS[scope]==len(set(r['raw_sha'] for r in rows)),'coverage or duplicate receipts')
    idx={}
    for r,j in zip(rows,plan,strict=True):
        need(all(r[k]==v for k,v in j.items()),'wrong job '+j['job_id'])
        need(r['run_id']==run and r['protocol']==protocol and r['fresh']==r['ids_equal']=='1','mixed batch or output drift')
        m,u,t,a=r['model'],r['unit'],r['turn'],r['arm']
        need(r['method']==ARMS[a] and r['gpu']==panel[u]['gpu'],'mapping')
        if scope=='speed':
            need(r['input_sha256']==panel[u]['fingerprint'] and r['input_tokens']==panel[u]['length'],'long input')
        idx[m,u,t,a]=r
        ar=idx[m,u,t,'AR']
        need(all(r[k]==ar[k] for k in ('gpu','input_sha256','input_tokens','history_sha256','output_sha256','output_tokens','stop')),'AR disagreement')
        need(r['history_sha256']==(idx[m,u,'1','AR']['output_sha256'] if t=='2' else ''),'history')
        need(r['first_tokens']=='1' and 1<=int(r['output_tokens'])==int(r['decode_tokens'])+1<=int(j['max_new_tokens']),'output limits')
        need(r['stop']=='stop' or (r['stop']=='length' and r['output_tokens']==j['max_new_tokens']),'stop')
        tt,sec,dt=map(float,(r['ttft'],r['seconds'],r['decode_seconds']))
        need(math.isfinite(sec) and 0<tt<=sec and 0<=dt and abs(sec-tt-dt)<1e-8,'time units')
        if a=='AR':need(not r['rounds'],'AR has draft rounds')
        else:
            hist=list(map(int,r['depth_hist'].split()))
            n,k,q,l=map(int,[r['rounds'],r['proposed'],r['decisions'],r['accepted']])
            need(len(hist)==15 and min(hist)>=0 and sum(hist)==n and sum(i*x for i,x in enumerate(hist,1))==k,'depth histogram')
            need(0<=l<=k and 0<=int(r['one_more'])<=n and int(r['non_emitting'])+n==int(r['verify_count']),'counter')
            need(n<=q<=k and k-q<=n,'decisions')
            need(a in SD and k-q==n and hist[0]==0,'unified stopping or depth')
            need(float(r['tau'])==TAUS[a],'tau')
    return idx
def audit_phase(d,scope):
    a=rd(d/'audit_raw.json')
    need(a['run_id']==d.name and a['protocol']==digest(d/'protocol.json') and a['physical']==COUNTS[scope],'bad protocol')
    need(all(a[k] is True for k in ('a1_ok','identity_ok','timing_ok','policy_ok','coverage_ok','graph_ok')),'failed raw audit')
    data=[]
    for g in '01':
        f='gpu'+g+'.csv'
        need(digest(d/f)==a['sha256'][f],'ledger changed')
        data+=csvread(d/f)
    validate_records(data,scope,d.name,a['protocol'])
    byid={x['job_id']:x for x in data}
    stream={};npack=nr=0
    with gzip.open(d/'public/packets.csv.gz','rt') as f:
        for x in csv.DictReader(f):
            u=x['job_id'];n=int(x['n']);off=float(x['offset'])
            old,tt,last,j=stream.get(u,(0,off,0,0))
            need(u in byid and n>old and (old or n==1) and off>=last and int(x['packet'])==j+1,'stream')
            stream[u]=n,tt,off,j+1;npack+=1
    ledger=defaultdict(Counter)
    with gzip.open(d/'public/rounds.csv.gz','rt') as f:
        for x in csv.DictReader(f):
            u=x['job_id'];a0=byid[u]['arm'];c=ledger[u]
            pos,end,k,l=map(int,(x['before'],x['after'],x['k'],x['accepted']))
            ms=list(map(int,x['decisions'].split()));actions=list(map(int,x['actions'].split()))
            need(a0!='AR' and int(x['round'])==c['rounds']+1 and pos==1+c['out'] and 1<=end-pos<=l+1<=k+1 and 1<=k<=15,'round')
            need(k+1==int(x['width']) and x['graph']=='1' and k-1==int(x['draft_steps']),'graph')
            need(1<=len(ms)<=14 and ms==list(range(1,len(ms)+1)) and actions==[-1]*(len(ms)-1)+[k],'invalid observation')
            gap=k-ms[-1];extra=int(x['one_more'])
            need(gap==1 and extra in (0,1),'unified stopping action')
            c.update(dict(out=end-pos,proposed=k,accepted=l,rounds=1,decisions=len(ms),one_more=extra,wall_ns=int(x['wall_ns']),sync_ns=int(x['wait_ns']),switch_ns=int(x['switch_ns'])))
            c[k]+=1;nr+=1
    need(set(stream)==set(byid) and (npack,nr)==(a['counts']['packets'],a['counts']['rounds']),'trace coverage')
    for u,r in byid.items():
        n,tt,last,j=stream[u];z=ledger[u]
        need(n==int(r['output_tokens']) and tt==float(r['ttft']) and last<=float(r['seconds']) and abs(float(r['seconds'])-tt-float(r['decode_seconds']))<1e-8,'clock mismatch')
        if r['arm']!='AR':
            need(z['out']==n-1 and all(z[k]==int(r[k]) for k in ('rounds','accepted','proposed','decisions','one_more','wall_ns','sync_ns','switch_ns')),'counter mismatch')
            need(list(map(int,r['depth_hist'].split()))==[z[k] for k in range(1,16)],'depth mismatch')
    put(d/'recheck.json',dict(scope=scope,passed=True,requests=len(data),packets=npack,rounds=nr,streams_sha=digest(d/'public/packets.csv.gz'),rounds_sha=digest(d/'public/rounds.csv.gz')))
    return data
def summarize(rows,B=B):
    from math import fsum,log,sqrt,exp
    verify()
    panel=units()
    need(len(rows)==960,'volume')
    group=defaultdict(list)
    for r in rows:group[r['model'],r['unit'],r['arm']].append(r)
    rng=np.random.Generator(np.random.PCG64(446));logs={}
    rates=[];effects=[];dist=[];checks=[];combined=[];best=[]
    metrics=['decode','e2e']
    for d in TASKS:
        strata=defaultdict(list)
        for r in panel:
            if r['dataset']==d:strata[int(r['gpu']),r['stratum'] if d in TASKS[3:] else 'all'].append(r['unit'])
        us=[];gp=[];weights=[]
        for (g,h),names in sorted(strata.items()):
            n=len(names);need(n==(2 if d in TASKS[3:] else 4),'block size')
            us+=sorted(names);gp+=[g]*n
            weights.append(rng.multinomial(n,[1/n]*n,size=B))
        need(len(us)==8 and gp==[0]*4+[1]*4,'card balance')
        W=np.vstack((np.ones(8),np.hstack(weights))).astype(np.float64)
        for m in MODELS:
            totals={};times={};local={}
            for arm in ARMS:
                subject=[group[m,u,arm]for u in us]
                need(all(len(v)==(2 if d=='MT' else 1)for v in subject),'dialogue or pairing')
                records=sum(subject,[])
                def tot(field):return sum(int(z[field])for z in records)
                row=dict(model=m,dataset=d,arm=arm,tau='' if arm=='AR' else f'{TAUS[arm]:.2f}',subjects=8,requests=len(records),output_tokens=tot('output_tokens'),ttft_ms=1e3*fsum(float(z['ttft'])for z in records)/len(records))
                for metric,key,tok in [('decode','decode_seconds','decode_tokens'),('e2e','seconds','output_tokens')]:
                    v=np.array([fsum(float(z[key])for z in unit)for unit in subject])
                    local[arm,metric]=v
                    duration=np.column_stack([W[:,:4]@v[:4],W[:,4:]@v[4:]])
                    need(np.isfinite(duration).all() and duration.min()>0,'invalid time')
                    times[arm,metric]=duration
                    row[metric+'_tps']=tot(tok)/fsum(v)
                    for i in range(2):
                        row[metric+'_gpu'+str(i)]=sum(int(z[tok])for z in records if int(z['gpu'])==i)/duration[0,i]
                    row[metric+'_xAR']=sqrt(float(np.prod(times['AR',metric][0]/duration[0])))
                row.update(dict.fromkeys('rounds mean_k mean_L delivered_per_round round_ms decisions_per_round decisions_per_1k_tokens one_more_pct locked_pct over8_pct sync_ms_per_1k_tokens'.split(),''))
                if arm!='AR':
                    n=tot('rounds');a=tot('proposed');l=tot('accepted');dt=tot('decode_tokens');cnt=tot('decisions')
                    need(n>0 and dt>0 and cnt+n==a,'counts')
                    h=np.array([list(map(int,v['depth_hist'].split()))for v in records],dtype=int).sum(0)
                    row.update(rounds=n,mean_k=a/n,mean_L=l/n,delivered_per_round=dt/n,round_ms=1000*fsum(local[arm,'decode'])/n,decisions_per_round=cnt/n,decisions_per_1k_tokens=1000*cnt/dt,one_more_pct=100*tot('one_more')/n,locked_pct=100*(n-tot('one_more'))/n,over8_pct=100*sum(h[8:])/n,sync_ms_per_1k_tokens=tot('sync_ns')/1e3/dt)
                    for j,c in enumerate(h,1):dist.append(dict(model=m,dataset=d,tau=row['tau'],k=j,rounds=int(c),pct=100*c/n))
                totals[arm]=row;rates.append(row)
            for metric in metrics:
                for arm in SD:
                    a,b=local[arm,metric],local[REF,metric]
                    ratio=times[REF,metric]/times[arm,metric]
                    lg=np.log(ratio).mean(1)
                    logs[m,d,arm,metric]=lg
                    gain=100*np.expm1(lg);lo,hi=np.quantile(gain[1:],[.025,.975])
                    match=np.sqrt(np.prod([totals[arm][metric+'_gpu'+i]/totals[REF][metric+'_gpu'+i]for i in '01']))
                    need(abs(match-1-gain[0]/100)<1e-8,'point estimate failed')
                    deleted=[]
                    for j in range(8):
                        g=gp[j];cross=ratio[0,1-g]
                        r=(times[REF,metric][0,g]-b[j])/(times[arm,metric][0,g]-a[j])
                        deleted.append(100*(sqrt(r*cross)-1))
                    effects.append(dict(model=m,dataset=d,tau=f'{TAUS[arm]:.2f}',arm=arm,metric=metric,gain_vs_040_pct=gain[0],lo95=lo,hi95=hi,gpu0_pct=100*(ratio[0,0]-1),gpu1_pct=100*(ratio[0,1]-1),wins=int((a<b).sum()),losses=int((a>b).sum()),ties=int((a==b).sum()),delete_one_min_pct=min(deleted),delete_one_max_pct=max(deleted)))
                curves=[tuple((a,logs[m,d,a,metric][0]))for a in SD]
                best.append(pick(m,d,metric,curves))
    for m in MODELS:
        for metric in metrics:
            for arm in SD:
                q=[logs[m,d,arm,metric]for d in TASKS]
                short=sum(q[:3])/3;long=(q[3]+q[4])/2
                for scope,x in [('short3',short),('speed_dev',long),('four',.75*short+.25*long)]:
                    logs[m,scope,arm,metric]=x
    for metric in metrics:
        for m in [*MODELS,'both']:
            for scope in ['short3','speed_dev','four']:
                curve=[]
                for arm in SD:
                    x=logs[m,scope,arm,metric] if m!='both' else sum(logs[n,scope,arm,metric] for n in MODELS)/2
                    gain=100*np.expm1(x);lo,hi=np.quantile(gain[1:],[.025,.975])
                    combined.append(dict(model=m,scope=scope,metric=metric,arm=arm,tau=f'{TAUS[arm]:.2f}',gain_vs_040_pct=gain[0],lo95=lo,hi95=hi))
                    curve.append((arm,x[0]))
                best.append(pick(m,scope,metric,curve))
    need([len(v) for v in [rates,effects,dist,combined,best]]==[100,180,1350,162,38],'summary counts')
    return {'rates':rates,'effects':effects,'depth':dist,'aggregate':combined,'best_observed':best}
def pick(m,d,metric,curve):
    top=max(v for a,v in curve)
    need(top>=0,'anchor missing')
    return dict(model=m,scope=d,metric=metric,observed_best_tau='|'.join(f'{TAUS[a]:.2f}'for a,v in curve if abs(v-top)<1e-12),best_gain_vs_040_pct=100*math.expm1(top),loss_040_vs_best_pct=-100*math.expm1(-top))
def finish(root):
    from report import outputs
    verify()
    rows=[]
    for scope in SCOPES:
        d=folder(root,scope)
        need(rd(d/'COMPLETED.json')['audit']==digest(d/'audit_raw.json'),'incomplete phase')
        rows+=audit_phase(d,scope)
    need(len({x['raw_sha'] for x in rows})==960,'receipt reuse')
    stats=summarize(rows);p=root/'tables'
    from recheck import independently
    independently(rows,stats)
    from anchor import compare,summary
    artifacts=outputs(stats)
    diffs=compare(rows)
    artifacts['anchor_check.csv']=csvbytes(diffs)
    artifacts['REPORT.md']+=summary(diffs)
    for name,values in stats.items():artifacts[name+'.csv']=csvbytes(values)
    for name,b in artifacts.items():put(p/name,b)
    put(p/'CHECKSUMS.sha256',''.join(digest(p/name)+'  '+name+'\n'for name in sorted(artifacts)).encode())
    from export_bundle import save
    save(root,rows)
    print('VERIFIED',p,flush=True)
if __name__=='__main__':
    os.umask(0o077);finish(Path(sys.argv[1]).resolve())
