"""Check all paired outputs, reconstruct clocks and actions, then compute stratified intervals."""
from __future__ import annotations
from plan import *
import numpy as np, math, gzip,sys
B=50000
PAIRS=(('FULL40','STATIC40','prediction'),('FULL40','NOLOCK40','stopping'),('NOEXT40','NOLOCK40','lock_given_no_extension'),('FULL40','NOEXT40','extension_given_lock'))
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
            if a!='FULL40':need(int(r['one_more'])==0,'unexpected extension')
            if a in ('STATIC40','FULL40'):need(k-q==n,'unexpected terminal step')
            if a=='STATIC40':need(hist[4]==n,'static depth no longer five')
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
            need(gap in (0,1) and extra in (0,1) and (not extra or (a0=='FULL40' and gap==1)),'extension')
            if a0 in ('STATIC40','FULL40'):need(gap==1,'final decision')
            if a0=='NOLOCK40':need(gap==0 or k==15,'unexpected early lock')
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
    # Entire MT dialogue is the sampling unit. Bootstrap weights are shared by both models and arms.
    panel=csvread(PACK/'panel.csv')
    one=defaultdict(list)
    for r in rows:one[r['model'],r['unit'],r['arm']].append(r)
    rng=np.random.Generator(np.random.PCG64(446))
    rates=[];effects=[];logs={};dist=[]
    for d in TASKS:
        by=defaultdict(list)
        for r in panel:
            if r['dataset']==d:by[int(r['gpu']),r['stratum']].append(r['unit'])
        keys=[];gpu=[];weights=[]
        for (g,st),uu in sorted(by.items()):
            n=len(uu);keys+=sorted(uu);gpu+=[g]*n
            weights.append(rng.multinomial(n,[1/n]*n,size=B))
        w=np.vstack((np.ones(len(keys)),np.hstack(weights))).astype(np.float64)
        for m in MODELS:
            times={};rmap={};per={}
            for arm in ARMS:
                group=[one[m,u,arm] for u in keys]
                need(all(len(x)==(2 if d=='MT' else 1) for x in group),'wrong number of turns')
                batch=sum(group,[])
                def total(k):return sum(int(r[k]) for r in batch)
                row=dict(model=m,dataset=d,arm=arm,subjects=len(keys),requests=len(batch),ttft_ms=1000*np.mean([float(r['ttft']) for r in batch]))
                for metric,clock,tokens in [('decode','decode_seconds','decode_tokens'),('e2e','seconds','output_tokens')]:
                    vec=np.array([math.fsum(float(x[clock]) for x in z) for z in group])
                    per[arm,metric]=vec
                    dur=np.column_stack([w[:,np.array(gpu)==g]@vec[np.array(gpu)==g] for g in range(2)])
                    need(np.isfinite(dur).all() and np.all(dur>0),'invalid total duration')
                    times[arm,metric]=dur
                    row[metric+'_tps']=total(tokens)/vec.sum()
                    for g in range(2):
                        row[metric+'_gpu'+str(g)]=sum(int(r[tokens]) for r in batch if r['gpu']==str(g))/dur[0,g]
                    row[metric+'_xAR']=np.sqrt(np.prod(times['AR',metric][0]/dur[0]))
                row.update(dict.fromkeys('rounds mean_k mean_L delivered_per_round round_ms decisions_per_round decisions_per_1k_tokens terminal_step_pct extension_pct over8_pct'.split(),''))
                if arm!='AR':
                    n=total('rounds');k=total('proposed');q=total('decisions');t=total('decode_tokens')
                    hist=np.sum([list(map(int,r['depth_hist'].split())) for r in batch],axis=0)
                    row.update(rounds=n,mean_k=k/n,mean_L=total('accepted')/n,delivered_per_round=t/n,
                               round_ms=1000*per[arm,'decode'].sum()/n,decisions_per_round=q/n,
                               decisions_per_1k_tokens=1000*q/t,terminal_step_pct=100*(k-q)/n,
                               extension_pct=100*total('one_more')/n,over8_pct=100*sum(hist[8:])/n)
                    for k,count in enumerate(hist,1):dist.append(dict(model=m,dataset=d,arm=arm,k=k,rounds=count,pct=100*count/n))
                rmap[arm]=row;rates.append(row)
            for a,b,label in PAIRS:
                for metric in ('decode','e2e'):
                    ratio=times[b,metric]/times[a,metric]
                    lg=np.log(ratio).mean(axis=1);logs[m,d,label,metric]=lg
                    gains=100*np.expm1(lg);ci=np.quantile(gains[1:],[.025,.975])
                    primary=metric=='decode' and label in ('prediction','stopping')
                    adj=np.quantile(gains[1:],[.025/20,1-.025/20]) if primary else ('','')
                    diff=per[b,metric]-per[a,metric]
                    # Independent point estimate from each card's unrounded rates.
                    point=100*(math.sqrt(math.prod(rmap[a][metric+'_gpu'+g]/rmap[b][metric+'_gpu'+g] for g in '01'))-1)
                    need(abs(point-gains[0])<1e-8,'point estimate mismatch')
                    effects.append(dict(model=m,dataset=d,metric=metric,effect=label,numerator=a,denominator=b,
                        gain_pct=gains[0],lo95=ci[0],hi95=ci[1],lo_family=adj[0],hi_family=adj[1],
                        gpu0_pct=100*(ratio[0,0]-1),gpu1_pct=100*(ratio[0,1]-1),
                        wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum())))
    aggregates=[]
    for m in MODELS:
        for a,b,label in PAIRS:
            for metric in ('decode','e2e'):
                x=[logs[m,d,label,metric] for d in TASKS]
                sp=(x[3]+x[4])/2;short=sum(x[:3])/3
                for name,lg in [('short3',short),('speed_dev',sp),('four_descriptive',(3*short+sp)/4)]:
                    gains=100*np.expm1(lg);lo,hi=np.quantile(gains[1:],[.025,.975])
                    aggregates.append(dict(model=m,scope=name,metric=metric,effect=label,numerator=a,denominator=b,gain_pct=gains[0],lo95=lo,hi95=hi))
    need((len(rates),len(effects),len(aggregates),len(dist))==(50,80,48,600),'result size')
    return rates,effects,aggregates,dist
def report(rates,effects,aggregates):
    r={(x['model'],x['dataset'],x['arm']):x for x in rates}
    e={(x['model'],x['dataset'],x['effect']):x for x in effects if x['metric']=='decode'}
    l=['# TAU40 四基准组件消融','',
       '两张 RTX 4090 按题分工。每个输入、模型和方法各执行一遍，合计 4,160 条正式请求。三项短任务复用此前 P2 的 320 个样本，SPEED-Bench 复用 32 道开发题。所有方法本轮重新计时。','',
       '表中为解码 tok/s。括号内为相对同卡普通解码的倍率。两项增益均以完整方法作分子，各自消融版本作分母。方括号列出 20 项主比较的 Bonferroni 同时区间，单位为百分比。','']
    def gain(x):return f"{x['gain_pct']:+.3f}% [{x['lo_family']:+.3f}, {x['hi_family']:+.3f}]"
    def speed(z):return f"{z['decode_tps']:.3f} ({z['decode_xAR']:.3f}×)"
    for m in MODELS:
        l+=['## Qwen3.5-'+m,'','|任务|普通解码|完整 TAU40|静态预测|关闭统一停止|动态预测增益|统一停止增益|','|---|---:|---:|---:|---:|---:|---:|']
        for d in TASKS:
            l.append('| '+' | '.join([NAMES[d]]+[speed(r[m,d,a]) for a in ('AR','FULL40','STATIC40','NOLOCK40')]+[gain(e[m,d,j]) for j in ('prediction','stopping')])+' |')
        l+=['']
    l+=['## 附录　统一停止规则的两个动作','','NOEXT40 保留提前锁定并关闭一步补齐。下列区间为逐项 95% 区间，供解释机制。','',
        '|模型|任务|NOEXT40 解码 tok/s（相对 AR 倍率）|关闭补齐时的锁定增益|已有锁定时的补齐增益|','|---|---|---:|---:|---:|']
    def secondary(x):return f"{x['gain_pct']:+.3f}% [{x['lo95']:+.3f}, {x['hi95']:+.3f}]"
    for m in MODELS:
        for d in TASKS:
            l.append('| '+' | '.join([m,NAMES[d],speed(r[m,d,'NOEXT40'])]+[secondary(e[m,d,j]) for j in ('lock_given_no_extension','extension_given_lock')])+' |')
    l+=['']
    l+=['## 解释与复核','','每次对同卡题目或整场双轮对话做配对重采样。MT-Bench 再按类别分层，SPEED-Bench 按熵分层。PCG64 种子 446，50,000 次。吞吐按两卡交付总量除以两卡用时之和，倍率和收益先按卡配对再作等权几何平均。因此倍率可能与两列合计吞吐直接相除略有差异。区间反映题间差异，无法单独估计重复计时波动。','',
        'STATIC40 保持原预测与同步路径，用训练侧静态曲线替换预测结果。NOLOCK40 同时关闭提前锁定和一步补齐。NOEXT40 只关闭一步补齐。两步增益存在嵌套，不能直接相加。','',
        'rates.csv 给出首 token 等待时间、端到端吞吐与逐轮指标。effects.csv 给出各卡增益、区间与题级胜平负。aggregate.csv 分列三项短任务和 SPEED 开发集。four_descriptive 将 SPEED 两档先等权合并，再按四个基准等权，仅供描述。未评测答案质量。']
    return ('\n'.join(l)+'\n').encode()
def finish(root):
    rows=[]
    for scope in SCOPES:
        d=folder(root,scope)
        need(rd(d/'COMPLETED.json')['audit']==digest(d/'audit_raw.json'),'phase incomplete')
        rows+=audit_phase(d,scope)
    need(len(set(r['raw_sha'] for r in rows))==4160,'non-unique records')
    z=summarize(rows);p=root/'tables'
    for arr,n in zip(z,['rates','effects','aggregate','depth'],strict=True):
        put(p/(n+'.csv'),csvbytes(arr))
    put(p/'REPORT.md',report(*z[:3]))
    put(p/'CHECKSUMS.sha256',''.join(digest(f)+'  '+f.name+'\n' for f in sorted(p.iterdir()) if f.name in ['rates.csv','effects.csv','aggregate.csv','depth.csv','REPORT.md']).encode())
    print('VERIFIED',p,flush=True)
if __name__=='__main__':
    os.umask(0o077);finish(Path(sys.argv[1]).resolve())
