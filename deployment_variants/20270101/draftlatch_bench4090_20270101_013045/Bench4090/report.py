"""Compute all paired contrasts from verified request counts, never per-request rate averages."""
from collections import defaultdict, Counter
import csv, json, math
from statistics import median
from datetime import datetime
from suite import DL, SV, CARDS, SIZES, tab, write, sha, need, load
N=50000
METRICS={'decode':('decode_tokens','decode_seconds'),'e2e':('output_tokens','seconds')}
LABEL={'AH':'Arena-Hard Creative Writing','RB':'RoleBench','LF':'LongFact-Concepts','GM':'三项等权几何平均'}
def tot(rows,k):return math.fsum(float(v[k]) for v in rows)
def rate(rows,metric):
    a,b=METRICS[metric]
    return tot(rows,a)/tot(rows,b)
def pct(a,b):return 100*(a/b-1)
def geo(values):return math.exp(math.fsum(math.log(t) for t in values)/len(values))
def resample(dataset,pairs,n,seed):
    # LF clusters by topic (1 or 2 requests), RB resamples within role, AH by prompt.
    # Both methods deliver identical tokens, so speed ratio is the inverse elapsed-time ratio.
    import numpy as np
    rng=np.random.default_rng(seed)
    groups=defaultdict(list)
    for i,(l,s) in enumerate(pairs):
        groups[l['stratum']].append(i)
    times=np.array([[float(s['decode_seconds']),float(l['decode_seconds']),
                     float(s['seconds']),float(l['seconds']),int(l['decode_tokens'])] for l,s in pairs])
    if dataset=='LF':
        times=np.stack([times[ix].sum(0) for ix in groups.values()])
        blocks=[list(range(len(times)))]
    else:
        blocks=list(groups.values())
    draws=np.zeros((n,5))
    for ids in blocks:
        k=len(ids)
        weights=rng.multinomial(k,[1/k]*k,size=n)
        draws+=weights@times[ids]
    with np.errstate(divide='ignore',invalid='ignore'):
        r=draws[:,[0,2]]/draws[:,[1,3]]
    r[draws[:,4]==0,0]=np.nan
    return r
def result(model,d,metric,rates,sample,n):
    import numpy as np
    s,l=rates[SV],rates[DL]
    value=100*(sample[np.isfinite(sample)]-1)
    need(len(value)>=.99*n,'too few valid bootstrap draws')
    lo,hi,lo6,hi6=np.quantile(value,[.025,.975,.025/6,1-.025/6])
    return dict(model=model,dataset=d,metric=metric,ar_tps=rates['ar'],svip_tps=s,dl_tps=l,delta_tps=l-s,
                gain_pct=pct(l,s),lo95=float(lo),hi95=float(hi),
                lower_family=float(lo6) if d!='GM' and metric=='decode' else '',
                upper_family=float(hi6) if d!='GM' and metric=='decode' else '',
                draws=len(value),dl_over_ar=l/rates['ar'],svip_over_ar=s/rates['ar'])
def analyze(rows,ph,n=N):
    import numpy as np
    ret={k:[] for k in ('effects','mechanism','pairs','ordering','early_stop')}
    for m in CARDS.values():
        macro=defaultdict(lambda:defaultdict(list)); draw=[]
        for di,d in enumerate(SIZES):
            rr=[x for x in rows if x['model']==m and x['dataset']==d]
            db=defaultdict(dict)
            for x in rr:
                a=x['arm'];u=x['unit']
                need(a in (DL,SV,'ar') and a not in db[u] and x['phase']==ph,'invalid pair metadata')
                need(x['audit_ok']==x['ids_equal']=='1','agreement missing')
                need(float(x['seconds'])>0 and 0<=float(x['decode_seconds'])<=float(x['seconds'])<float('inf'),'time')
                db[u][a]=x
            units=sorted(db)
            need(len(units)==SIZES[d]*(2 if ph=='02_holdout' else 1),'panel size')
            for unit,e in db.items():
                need(set(e)=={'ar',DL,SV},'missing methods')
                need(all(len({r[k] for r in e.values()})==1 for k in ('gpu','input_sha256','output_sha256','output_tokens','stop','decode_tokens','stratum')),'AR mismatch')
            arms={a:[db[u][a] for u in units] for a in ('ar',SV,DL)}
            pp=list(zip(arms[DL],arms[SV]))
            draws=resample(d,pp,n,446+di+(100 if ph=='02_holdout' else 0))
            draw.append(draws)
            for idx,t in enumerate(METRICS):
                rates={a:rate(r,t) for a,r in arms.items()}
                for a,v in rates.items():macro[t][a].append(v)
                ret['effects'].append(result(m,d,t,rates,draws[:,idx],n))
            local=[]
            for l,s in pp:
                valid=int(l['decode_tokens'])>0
                entry=dict(model=m,dataset=d,unit=l['unit'],input_tokens=l['input_tokens'],output_tokens=l['output_tokens'],stop=l['stop'],
                           dl_first=int(l['slot']=='1'),svip_rounds=s['rounds'],dl_rounds=l['rounds'],
                           svip_k1_pct=100*int(s['depth_hist'].split()[0])/int(s['rounds']) if valid else '',
                           svip_decode_s=s['decode_seconds'],dl_decode_s=l['decode_seconds'],
                           gain_pct=pct(float(s['decode_seconds']),float(l['decode_seconds'])) if valid else '',
                           e2e_gain_pct=pct(float(s['seconds']),float(l['seconds'])))
                ret['pairs'].append(entry)
                if valid:local.append(entry)
            for first in (DL,SV):
                group=[(l,s) for l,s in pp if (l if first==DL else s)['slot']=='1']
                need(len(group)*2==len(pp),'order imbalance')
                ret['ordering'].append(dict(model=m,dataset=d,first=first,n=len(group),
                    gain_pct=pct(sum(float(s['decode_seconds']) for l,s in group),sum(float(l['decode_seconds']) for l,s in group))))
            mid=median(e['svip_k1_pct'] for e in local)
            for which,items in [('lower',[e for e in local if e['svip_k1_pct']<=mid]),('upper',[e for e in local if e['svip_k1_pct']>mid])]:
                ret['early_stop'].append(dict(model=m,dataset=d,svip_k1_median_pct=mid,group=which,n=len(items),
                    median_gain_pct=median(e['gain_pct'] for e in items) if items else '',
                    wins=sum(e['gain_pct']>0 for e in items)))
            def stats(a):
                z=arms[a];k=tot(z,'rounds');prop=tot(z,'proposed')
                need(k>0 and prop>0,'empty dataset')
                return dict(depth=prop/k,delivered=tot(z,'decode_tokens')/k,round_ms=1000*tot(z,'decode_seconds')/k,
                    k1_pct=100*sum(int(x['depth_hist'].split()[0]) for x in z)/k,
                    cap15_pct=100*sum(int(x['depth_hist'].split()[-1]) for x in z)/k,
                    accepted_pct=100*tot(z,'accepted')/prop,
                    calls_1k=1000*tot(z,'calls')/tot(z,'decode_tokens'))
            sv=stats(SV);dl=stats(DL)
            ret['mechanism'].append(dict(model=m,dataset=d,n=len(pp),valid=len(local),
                wins=sum(e['gain_pct']>0 for e in local),ties=sum(e['gain_pct']==0 for e in local),
                losses=sum(e['gain_pct']<0 for e in local),median_gain_pct=median(e['gain_pct'] for e in local),
                cap1024=sum(x['stop']=='length' for x in arms['ar']),mean_output=tot(arms['ar'],'output_tokens')/len(pp),
                delivered_gain_pct=pct(dl['delivered'],sv['delivered']),round_time_gain_pct=pct(dl['round_ms'],sv['round_ms']),
                **{'svip_'+k:v for k,v in sv.items()},**{'dl_'+k:v for k,v in dl.items()}))
        pooled=np.exp(np.mean(np.log(np.stack(draw)),axis=0))
        for j,t in enumerate(METRICS):
            ret['effects'].append(result(m,'GM',t,{a:geo(v) for a,v in macro[t].items()},pooled[:,j],n))
    return ret

def lines(ph,data):
    out=['## '+('独立复测' if ph=='02_holdout' else '初筛'),'',
         '每个模型与任务分别汇总，同卡单请求。速率为纯解码 tok/s，百分比为 DraftLatch 相对 SVIP 的变化。区间为逐项 95% 配对区间。','',
         '| 模型 | 任务 | AR | SVIP | DraftLatch | 纯解码增益 | 95% 区间 | 端到端增益 | 胜 / 有效题 |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for e in data['effects']:
        if e['metric']!='decode':continue
        m,d=e['model'],e['dataset']
        other=next(x for x in data['effects'] if (x['model'],x['dataset'],x['metric'])==(m,d,'e2e'))
        win=next((f"{q['wins']}/{q['valid']}" for q in data['mechanism'] if (q['model'],q['dataset'])==(m,d)),'—')
        out.append(f"| {m} | {LABEL[d]} | {e['ar_tps']:.3f} | {e['svip_tps']:.3f} | {e['dl_tps']:.3f} | {e['gain_pct']:+.3f}% | [{e['lo95']:+.3f}%, {e['hi95']:+.3f}%] | {other['gain_pct']:+.3f}% | {win} |")
    out+=['','| 模型 | 任务 | SVIP 首枚停止 | 深度 SVIP → DL | 每轮交付变化 | 每轮耗时变化 | 达上限 / 总题 |',
          '|---|---|---:|---:|---:|---:|---:|']
    for q in data['mechanism']:
        out.append(f"| {q['model']} | {q['dataset']} | {q['svip_k1_pct']:.2f}% | {q['svip_depth']:.2f} → {q['dl_depth']:.2f} | {q['delivered_gain_pct']:+.2f}% | {q['round_time_gain_pct']:+.2f}% | {q['cap1024']}/{q['n']} |")
    return out+['']
def phase(root,ph,rows,site):
    dst=root/'share';dst.mkdir(exist_ok=True)
    data=analyze(rows,ph)
    for k,rr in data.items():write(dst/(ph+'_'+k+'.csv'),tab(rr))
    detail='\n'.join(lines(ph,data))
    write(dst/(ph+'.md'),detail.encode())
    print(detail,flush=True)
def loadcheck(root):
    path=root/'logs/telemetry.jsonl'
    end=(root/'02_holdout/audited.json').stat().st_mtime
    n=bad=warn=0
    temps=defaultdict(list);clocks=defaultdict(list)
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                x=json.loads(line)
                if datetime.fromisoformat(x['utc']).timestamp()>end:continue
                n+=1
                if 'warning' in x:warn+=1
                counts=Counter(r.split(',')[0].strip() for r in x.get('compute-apps',[]) if r.strip())
                if any(v>1 for v in counts.values()):bad+=1
                for r in x.get('gpu',[]):
                    fields=next(csv.reader([r],skipinitialspace=True))
                    temps[fields[0]].append(int(fields[4]))
                    if int(fields[3])>40:clocks[fields[0]].append(int(fields[5]))
            except (KeyError,ValueError,IndexError):warn+=1
    return dict(samples=n,multi_process_samples=bad,failures=warn,
                max_temp={k:max(v) for k,v in temps.items() if v},
                active_sm_mhz={k:[min(v),max(v)] for k,v in clocks.items() if v})
def finish(root):
    dst=root/'share'
    monitor=dst/'telemetry.json'
    if not monitor.exists():write(monitor,loadcheck(root))
    status=json.loads(monitor.read_text())
    site=json.loads((root/'site.json').read_text())
    policy={m:q['svip_threshold'] for m,q in site['models'].items()}
    write(dst/'protocol.json',dict(panel=site['panel'],package=site['package'],manifest=site['plan'],
        versions=site['versions'],model_ids={m:q['model'] for m,q in site['models'].items()},
        svip_tuned_speed8=policy,controller='single104',tau=.4,kmax=15,cap=1024,bootstrap=N))
    flag='存在负载或采样异常，请复查原始遥测。' if (not status['samples'] or status['multi_process_samples'] or status['failures']) else '采样未发现同卡多进程。间隔采样可能漏掉短暂干扰。'
    out=['# DraftLatch 与 SVIP 在三个新增工作负载上的吞吐','',
        '同题同卡，greedy，batch 1，关闭思考，保留完整词表。三种方法的输入、输出 token 与停止记录已核验。以下为自定义吞吐测试，不代表原数据集的质量分数。','',
        f"设备采样 {status['samples']} 次，多进程采样 {status['multi_process_samples']} 次，遥测异常 {status['failures']} 次。{flag}",'']
    for ph in ('02_holdout','01_pilot'):out.append((dst/(ph+'.md')).read_text())
    out+=['### 解读','',
        '主结论以留题复测为准。各任务以总 token 数除以总时间，综合值取三个任务速率的等权几何平均。解码去除首包，端到端包含预填充。无后续 token 的输入仍保留在汇总中，不计入逐题解码胜率。',
        '每个方法每题测一次。50,000 次配对 bootstrap 反映本次样本构成的不确定性，不能估计同题重复测速误差。RoleBench 角色内重采样，LongFact 按主题整组重采样，Arena-Hard 按题重采样。effects 中的 lower_family 与 upper_family 给出每阶段六个分任务解码比较的 Bonferroni 校正区间。',
        '区间跨零时提速证据不足。early_stop 按同模型同任务的 SVIP 首枚停止占比中位数分组，等于中位数归入低组，仅用于探索。每轮耗时由解码总时长除以交付轮数得到。两种模型固定在不同物理卡上，不能据此单独归因模型规模。']
    write(dst/'REPORT.zh.md',('\n'.join(out)+'\n').encode())
    names=['REPORT.zh.md','telemetry.json','protocol.json']
    for ph in ('01_pilot','02_holdout'):
        names+=[ph+'.md']+[ph+'_'+s+'.csv' for s in ['effects','pairs','mechanism','early_stop','ordering']]
    write(dst/'SHA256SUMS',''.join(sha(dst/f)+'  '+f+'\n' for f in sorted(names)).encode())
    write(root/'ANALYZED.json',dict(summary=sha(dst/'SHA256SUMS'),audit=sha(root/'QUEUE_AUDITED.json')))
    print('REPORT',dst/'REPORT.zh.md',flush=True)
