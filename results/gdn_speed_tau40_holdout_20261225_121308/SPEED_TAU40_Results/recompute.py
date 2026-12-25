"""Recompute the tables from anonymized timings and traces. Python >=3.10, NumPy >=1.22."""
from pathlib import Path
import io,csv,gzip,math,statistics,hashlib,json,sys
from collections import Counter,defaultdict
import numpy as np
MODELS=('9B','4B')
BANDS=('8K','32K')
ARMS=('AR','Fixed','Draft & Verify','SpecDec++','SVIP','S-fast','Utility-V3','TAU40')
B=50000
CLOCKS={'decode':('decode_tokens','decode_seconds'),'e2e':('output_tokens','seconds')}
def need(c,why):
    if not c:raise ValueError(why)
def validate(data):
    need(len(data)==len({x['job_id'] for x in data})==1024,'request coverage')
    pairs=defaultdict(dict)
    for x in data:
        m,d,a,g,k=x['model'],x['dataset'],x['arm'],x['gpu'],x['unit']
        need(a in ARMS and m in MODELS and d in BANDS and g in '01','dimensions')
        n=int(k.rsplit('-',1)[-1]);grp='speed32' if d=='32K' else 'speed8'
        need(0<=n<32 and k==f'ho-{grp}-{n:02d}' and x['stratum']=='Q'+str(1+n//8) and g==str(n%2),'holdout mapping')
        acts=('ar','fixed4' if (m,d)==('9B','32K') else 'fixed5','dv','specpp','svip-tuned','svip-h16' if d=='8K' else 'svip-h24','v3','linearTau11')
        need(x['method']==acts[ARMS.index(a)] and x['ids_equal']==x['fresh']=='1','arm or AR check')
        p=pairs[m,k];need(a not in p,'duplicate arm');p[a]=x
        need(1<=int(x['output_tokens'])==int(x['decode_tokens'])+1<=4096,'tokens')
        need(x['stop']=='stop' or (x['stop']=='length' and int(x['output_tokens'])==4096),'natural stop')
        tt,s,t=[float(x[y])for y in ('ttft','seconds','decode_seconds')]
        need(math.isfinite(s) and 0<tt<=s and t>=0 and abs(tt+t-s)<1e-8,'clock')
        if a=='AR':
            need(x['rounds']=='' and x['position']=='0','invalid AR');continue
        r,v,f,b,l,p0,act=map(int,[x[n]for n in ('rounds','verify_count','non_emitting','proposed','accepted','one_more','decisions')])
        hist=list(map(int,x['depth_hist'].split()))
        need(r+f==v and 0<=f and 0<=l<=b and 0<=p0<=r and len(hist)==15 and sum(hist)==r and min(hist)>=0 and sum(j*c for j,c in enumerate(hist,1))==b,'depth')
        if a=='TAU40':need(b-act==r and hist[0]==0,'TAU40 terminal decision')
        if a=='Fixed':need(act==0 and hist[int(x['method'][5:])-1]==r,'native fixed')
    need(len(pairs)==128,'paired units')
    for (m,k),p in pairs.items():
        need(set(p)==set(ARMS) and {int(x['position']) for x in p.values()}==set(range(8)),'complete block')
        need(all(len({x[j]for x in p.values()})==1 for j in ('stop','output_tokens','gpu','input_tokens')),'AR block')
        need(p['AR']['input_tokens']==pairs['9B',k]['AR']['input_tokens'],'cross-model prompt length')
def verify_streams(data,folder):
    idx={x['job_id']:x for x in data}
    packets={};ledger=defaultdict(Counter)
    with gzip.open(folder/'packets.csv.gz','rt')as f:
        for x in csv.DictReader(f):
            u=x['job_id'];n=int(x['n']);off=float(x['offset']);old,tt,last,j=packets.get(u,(0,off,0,0))
            need(u in idx and n>old and (old or n==1) and off>=last and int(x['packet'])==j+1,'packet')
            packets[u]=n,tt,off,j+1
    with gzip.open(folder/'rounds.csv.gz','rt')as f:
        for x in csv.DictReader(f):
            u=x['job_id'];r=idx[u];a=r['arm'];c=ledger[u]
            pos,end,k,l=map(int,[x[t]for t in ('before','after','k','accepted')])
            ms=list(map(int,x['decisions'].split()));acts=list(map(int,x['actions'].split()))
            need(a!='AR' and pos==1+c['tokens'] and c['rounds']+1==int(x['round']),'round ordering')
            need(1<=k<=15 and 1<=end-pos<=l+1<=k+1 and (end-pos==l+1 or end==int(r['output_tokens'])),'accepted prefix')
            need(int(x['width'])==k+1 and int(x['draft_steps'])==k-1 and x['graph']=='1','speculation graph')
            if a=='Fixed':need(not ms and not acts and k==int(r['method'][5:]),'fixed')
            else:
                need(ms and len(ms)==len(acts) and acts[-1]==k and all(t<0 and ms[j]-t==ms[j+1] for j,t in enumerate(acts[:-1])),'actions')
                need(ms[0]==(2 if a=='SpecDec++' else 1) and ms[-1]<15,'decision start')
                if a=='Utility-V3':need(k>=ms[-1] and all(v in (-1,-2)for v in acts[:-1]),'v3')
                else:
                    need(ms==list(range(ms[0],ms[-1]+1)),'stride')
                    need(k==ms[-1]+1 if a=='TAU40' else k==ms[-1] or (k==15 and ms[-1]==14),'stop')
            c.update(tokens=end-pos,rounds=1,proposed=k,accepted=l,decisions=len(ms),one_more=int(x['one_more']),
                     wall_ns=int(x['wall_ns']),sync_ns=int(x['wait_ns']),switch_ns=int(x['switch_ns']),feedback_reads=int(x['feedback_read']))
            c[k]+=1
    for u,x in idx.items():
        n,t,last,j=packets[u]
        need(n==int(x['output_tokens']) and abs(t-float(x['ttft']))<1e-8 and last<=float(x['seconds'])+1e-8,'packet clock')
        if x['arm']!='AR':
            c=ledger[u];need(c['tokens']==n-1 and all(c[k]==int(x[k])for k in ('rounds','proposed','accepted','decisions','one_more','wall_ns','sync_ns','switch_ns','feedback_reads')),'round aggregates')
            need([c[k]for k in range(1,16)]==list(map(int,x['depth_hist'].split())),'histogram')
    return dict(packets=sum(v[-1] for v in packets.values()),rounds=sum(c['rounds']for c in ledger.values()))
def bweights(rng):
    v=np.empty((B+1,16),np.float64);v[0]=1
    for j in range(4):v[1:,4*j:4*j+4]=rng.multinomial(4,[.25]*4,size=B)
    return v
def encode(rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=rows[0],lineterminator='\n');w.writeheader()
    for x in rows:w.writerow({k:format(float(v),'.9f') if isinstance(v,(float,np.floating)) else v for k,v in x.items()})
    return s.getvalue().encode()
def ci(v,p=.05):
    return np.quantile(v[1:],[p/2,1-p/2])
def compute(data):
    validate(data)
    rates=[];cards=[];effects=[];diagnostics=[];comparisons={};rng=np.random.default_rng(446)
    for d in BANDS:
        # Same prompt draws across all eight arms AND both models. GPU x quartile blocks are independent.
        weights={g:bweights(rng) for g in '01'}
        for m in MODELS:
            pool=[r for r in data if r['dataset']==d and r['model']==m]
            by={a:sorted([x for x in pool if x['arm']==a],key=lambda x:(x['gpu'],x['unit']))for a in ARMS}
            for a,rs in by.items():
                full=lambda k:sum(int(r[k]) for r in rs)
                if a!='AR':
                    n=full('rounds');v=full('verify_count');p=full('proposed')
                    div=lambda u,z:u/z if z else ''
                    diagnostics.append(dict(model=m,dataset=d,arm=a,verify=v,rounds=n,proposed=p,accepted=full('accepted'),mean_k=div(p,n),
                     accepted_per_round=div(full('accepted'),n),accepted_fraction=div(full('accepted'),p),decode_tokens_per_verify=div(full('decode_tokens'),v),
                     ms_per_verify=div(1000*math.fsum(float(r['decode_seconds'])for r in rs),v),decisions_per_round=div(full('decisions'),n),
                     sync_us_per_round=div(full('sync_ns')/1000,n),switch_us_per_round=div(full('switch_ns')/1000,n),one_more=full('one_more'),
                     **{f'k{j+1}':sum(int(r['depth_hist'].split()[j]) for r in rs) for j in range(15)}))
            for metric,(nk,ck) in CLOCKS.items():
                draw={};raw={}
                for g in '01':
                    ll=[[x for x in by[a] if x['gpu']==g] for a in ARMS]
                    need(all(Counter(x['stratum'] for x in v)=={f'Q{j}':4 for j in range(1,5)} for v in ll),'stratum size')
                    mat=np.array([[float(x[ck]) for x in v]for v in ll]).T
                    sums=weights[g]@mat
                    need(np.all(sums>0),'zero elapsed time in bootstrap')
                    n=sum(int(x[nk]) for x in ll[0]);need(n>0,'no timed tokens')
                    for j,a in enumerate(ARMS):
                        draw[g,a]=sums[:,j];raw[g,a]=(n,math.fsum(float(x[ck])for x in ll[j]))
                        cards.append(dict(model=m,dataset=d,gpu=g,metric=metric,arm=a,method=ll[j][0]['method'],tokens=n,seconds=raw[g,a][1],tps=n/raw[g,a][1],xAR=sums[0,0]/sums[0,j]))
                def speed(a,b):
                    return np.sqrt((draw['0',b]/draw['0',a])*(draw['1',b]/draw['1',a]))
                def pooled(a):return sum(raw[g,a][0] for g in '01')/sum(raw[g,a][1] for g in '01')
                for a in ARMS:
                    mult=speed(a,'AR');lo,hi=ci(mult)
                    rates.append(dict(model=m,dataset=d,metric=metric,arm=a,method=by[a][0]['method'],questions=32,tps=pooled(a),
                                  pooled_xAR=pooled(a)/pooled('AR'),paired_xAR=mult[0],xAR_low95=lo,xAR_high95=hi,
                                  paired_xFixed=speed(a,'Fixed')[0],mean_ttft_ms=1000*statistics.mean(float(r['ttft']) for r in by[a])))
                for a in ARMS[:-1]:
                    r=speed('TAU40',a);comparisons[m,d,metric,a]=r
                    # Independent scalar recomputation using token rates per device.
                    def point(c,g):
                        z=[x for x in by[c] if x['gpu']==g]
                        return sum(int(x[nk]) for x in z)/math.fsum(float(x[ck]) for x in z)
                    check=statistics.geometric_mean(point('TAU40',g)/point(a,g) for g in '01')
                    need(math.isclose(r[0],check,rel_tol=1e-11),'point recomputation')
    for mm,dd in [(m,d) for m in MODELS for d in BANDS]+[(m,'Both') for m in MODELS]+[('Both','Both')]:
        for metric in CLOCKS:
            for a in ARMS[:-1]:
                blocks=[x for (m,d,t,c),x in comparisons.items() if (m==mm or mm=='Both') and (d==dd or dd=='Both') and t==metric and c==a]
                val=np.prod(blocks,axis=0)**(1/len(blocks));pct=(val-1)*100
                lo,hi=ci(pct);primary=a=='Fixed' and metric=='decode' and len(blocks)==1
                left,right=ci(pct,.05/4) if primary else ('','')
                effects.append(dict(model=mm,dataset=dd,metric=metric,reference=a,tau40_x=val[0],gain_pct=pct[0],
                               low95=lo,high95=hi,low98_75=left,high98_75=right,
                               conclusion=('faster' if left>0 else 'slower' if right<0 else 'uncertain') if primary else 'descriptive'))
    return {'rates':rates,'effects':effects,'cards':cards,'mechanism':diagnostics}
def report(t):
    q={(x['model'],x['dataset'],x['metric'],x['arm']):x for x in t['rates']}
    a=['# SPEED-Bench 独立留出对比','',
       '本次只评测高熵 open_books。8K 和 32K 各 32 题，两种模型共用题面，每个模型每题每方法一次。每档每张卡 16 题，合计 1,024 个正式请求。所有投机输出逐 token 对齐同卡新测 AR。','',
       '两表给出总 token 数除以总用时得到的 tok/s。括号内为各卡分别与 AR 配对后取等权几何平均的倍率，因此与汇总速度直接相除可能略有差别。解码计时从首枚返回后开始，端到端从请求发出开始。','']
    for m in MODELS:
        a+=['## Qwen3.5-'+m,'','| 方法 | 8K 解码 | 32K 解码 | 8K 端到端 | 32K 端到端 |','|---|---:|---:|---:|---:|']
        for arm in ARMS:
            name=arm
            if arm=='Fixed':name+='（8K / 32K 分别为 '+('5 / 4' if m=='9B' else '5 / 5')+' 枚）'
            if arm=='TAU40':name='**TAU40**'
            cells=[name]
            for metric in CLOCKS:
                for d in BANDS:
                    r=q[m,d,metric,arm];cells.append(f"{r['tps']:.3f}（{r['paired_xAR']:.3f}×）")
            a+=['| '+' | '.join(cells)+' |']
        a+=['']
    a+=['## TAU40 相对开发集选定的固定深度','','| 模型 | 长度 | 解码增益 | 98.75% 区间 | 判定 |','|---|---|---:|---|---|']
    for x in t['effects']:
        if x['conclusion']=='descriptive':continue
        note={'faster':'加速','slower':'减速','uncertain':'证据不足'}[x['conclusion']]
        a.append(f"| {x['model']} | {x['dataset']} | {x['gain_pct']:+.3f}% | [{x['low98_75']:+.3f}%, {x['high98_75']:+.3f}%] | {note} |")
    a+=['','每个长度按 GPU 和输入长度四分位分层，在层内整题有放回抽样 50,000 次，种子 446。所有方法和两个模型共享每题的抽样权重。四项主比较使用 Bonferroni 校正的百分位区间。其余逐项 95% 区间仅用于描述。聚合值对各档和模型的倍率取等权几何平均。','',
        '固定深度在旧开发集 1 至 15 枚中按总解码吞吐选定。TAU40 使用冻结的 F1b 和 τ=0.40，S-fast 的两档熵阈值为 1.6 和 2.4。Utility-V3 是项目内对照。每个模型先集中运行 AR，七种投机方法的顺序在题间平衡。单遍计时无法分离所有系统漂移，结果仅适用于本次负载和配置。','',
        '详细比较见 effects.csv。rates.csv 同时保留直接汇总倍率和同卡配对倍率。cards.csv 为分卡结果，mechanism.csv 为轮次统计。','']
    return '\n'.join(a).encode()
def verify_public(folder):
    for s in (folder/'CHECKSUMS.sha256').read_text().splitlines():
        h,k=s.split('  ',1);need(hashlib.sha256((folder/k).read_bytes()).hexdigest()==h,k)
    with (folder/'requests.csv').open()as f:rows=list(csv.DictReader(f))
    counts=verify_streams(rows,folder);t=compute(rows)
    exp=json.loads((folder/'design.json').read_bytes());need(counts==exp['counts'],'trace counts')
    for name,values in t.items():
        with (folder/(name+'.csv')).open()as f:obs=list(csv.DictReader(f))
        for x,y in zip(values,obs,strict=True):
            need(set(x)==set(y),'columns')
            for k,v in x.items():
                if isinstance(v,(float,np.floating)):need(math.isclose(float(y[k]),v,rel_tol=1e-8,abs_tol=1e-8),name+' '+k)
                else:need(str(v)==y[k],name+' '+k)
    need(report(t)==(folder/'REPORT.md').read_bytes(),'report')
    print('PASS 1024 requests, 128 matched groups, all point estimates, paired intervals and traces')
if __name__=='__main__':verify_public(Path(__file__).resolve().parent)
