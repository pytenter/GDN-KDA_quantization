"""Within-card paired throughput, with pre-specified Best Fixed contrasts."""
from collections import defaultdict
import json, math
import numpy as np
import suite as S
from loadcheck import loadcheck

N=50000
PAIR=('RB-00-0932','RB-00-2255')
DATA={'RB':'RoleBench','AH':'Arena-Hard v2.0 Creative Writing','GM':'双任务等权几何平均'}
COLS=('phase','model','dataset','unit','slot','arm','actual_arm','input_tokens','output_tokens','decode_tokens','seconds','decode_seconds','stop','ids_equal','rounds','proposed','accepted','calls','depth_hist')
def rate(q,c):
    return sum(int(x['decode_tokens' if c=='decode' else 'output_tokens']) for x in q)/math.fsum(float(x['decode_seconds' if c=='decode' else 'seconds']) for x in q)
def pct(v):return 100*(v-1)
def bulk(data,model,d,cluster,n):
    sets=defaultdict(dict)
    for r in data:
        st=r['stratum'] if d=='RB' else 'AH'
        u=r['unit']
        if cluster and u==PAIR[1]:u=PAIR[0]
        slot=sets[st].setdefault(u,np.zeros((len(S.EVAL),2)))
        slot[S.EVAL.index(r['arm'])]+=float(r['decode_seconds']),float(r['seconds'])
    rng=np.random.default_rng(4461+(d=='AH')+2*int(cluster))
    acc=np.zeros((n,len(S.EVAL),2))
    for st in sorted(sets):
        units=sets[st];k=len(units)
        w=rng.multinomial(k,[1/k]*k,size=n)
        for col,u in enumerate(sorted(units)):
            acc+=w[:,col,None,None]*units[u]
    # Same generated sequence for every method. Token totals cancel.
    S.need(np.all(acc>0),'degenerate bootstrap timing')
    return acc/acc[:,[-1],:]
def effect(m,d,control,c,ref,dl,z,cluster=False):
    v=pct(z)
    lo,hi=np.quantile(v,[.025,.975])
    main=control==S.BEST and c=='decode' and d!='GM'
    l4,u4=np.quantile(v,[.025/4,1-.025/4]) if main else ('','')
    return dict(model=m,dataset=d,control=control,clock=c,control_tps=ref,dl_tps=dl,
                delta_tps=dl-ref,gain_pct=pct(dl/ref),lo95=lo,hi95=hi,lo_family4=l4,hi_family4=u4,
                resampling='role_cluster' if cluster else 'paired')
def analyze(rows,choices,n=N):
    rates=[];eff=[];sensitivity=[];orders=[]
    for m in S.CARDS.values():
        dist={};speed={}
        for d in S.SIZES:
            part=[x for x in rows if x['dataset']==d and x['model']==m]
            lookup={(x['arm'],x['unit']):x for x in part}
            S.need(len(part)==len(lookup)==640,'missing eval cell')
            dist[d]=bulk(part,m,d,False,n)
            if d=='RB':alt=bulk(part,m,d,True,n)
            for a in S.EVAL:
                q=[x for x in part if x['arm']==a]
                S.need(len(q)==80 and len({x['actual_arm'] for x in q})==1,'method drift')
                for c in ('decode','e2e'):
                    speed[d,a,c]=rate(q,c)
                rounds=sum(int(x['rounds'] or 0) for x in q)
                def avg(key,scale=1):
                    return scale*math.fsum(float(x[key]) for x in q)/rounds if rounds else ''
                rates.append(dict(model=m,dataset=d,arm=a,actual_arm=q[0]['actual_arm'],n=len(q),
                         decode_tps=speed[d,a,'decode'],e2e_tps=speed[d,a,'e2e'],
                         decode_x_ar=speed[d,a,'decode']/speed[d,'ar','decode'],e2e_x_ar=speed[d,a,'e2e']/speed[d,'ar','e2e'],
                         capped=sum(x['stop']=='length' for x in q),at_limit=sum(int(x['output_tokens'])==1024 for x in q),
                         depth=avg('proposed'),tokens_round=avg('decode_tokens'),round_ms=avg('decode_seconds',1000)))
                if a==S.DL:continue
                if a==S.BEST:S.need(q[0]['actual_arm']=='fixed'+str(choices[m+'/'+d]),'wrong locked k')
                for order in (['all'] if a=='ar' else ['all','DL_first','DL_later']):
                    chosen=[x for x in q if order=='all' or (int(lookup[S.DL,x['unit']]['slot'])<int(x['slot']))==(order=='DL_first')]
                    z=[lookup[S.DL,x['unit']] for x in chosen]
                    usable=[(float(x['decode_seconds']),float(y['decode_seconds'])) for x,y in zip(chosen,z) if int(x['decode_tokens'])>0]
                    orders.append(dict(model=m,dataset=d,control=a,order=order,n=len(chosen),eligible=len(usable),
                                       wins=sum(l>r for l,r in usable),ties=sum(l==r for l,r in usable),
                                       gain_pct=pct(rate(z,'decode')/rate(chosen,'decode'))))
        for i,a in enumerate(S.EVAL[:-1]):
            for j,c in enumerate(('decode','e2e')):
                for d in ('RB','AH','GM'):
                    def val(b):
                        if d=='GM':return math.sqrt(speed['RB',b,c]*speed['AH',b,c])
                        return speed[d,b,c]
                    z=np.sqrt(dist['RB'][:,i,j]*dist['AH'][:,i,j]) if d=='GM' else dist[d][:,i,j]
                    eff.append(effect(m,d,a,c,val(a),val(S.DL),z))
                    if d=='RB' and a==S.BEST and c=='decode':
                        sensitivity.append(effect(m,d,a,c,val(a),val(S.DL),alt[:,i,j],True))
    return dict(rates=rates,effects=eff,rb_cluster=sensitivity,ordering=orders)

def summary(result,choices,grid):
    R={(r['model'],r['dataset'],r['arm']):r for r in result['rates']}
    E={(r['model'],r['dataset'],r['control'],r['clock']):r for r in result['effects']}
    O={(r['model'],r['dataset']):r for r in result['ordering'] if r['control']==S.BEST and r['order']=='all'}
    lines=['# DraftLatch 与开发集选深的 Best Fixed','',
    '普通 RTX 4090 单请求，GPU 0 跑 9B，GPU 1 跑 4B。每个任务用 40 题选深，再用另外 80 题同卡实测八法。所有速率单位均为 tok/s。',
    '', '## 留题结果','',
    '| 模型 | 任务 | 选定 k | Fixed | DraftLatch | Δ tok/s | 解码增益 | 配对 95% CI | 四项校正 CI | 端到端增益 | 胜出 / 有效题 |',
    '|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|']
    for m in S.CARDS.values():
        for d in DATA:
            dec=E[m,d,S.BEST,'decode'];ee=E[m,d,S.BEST,'e2e']
            f=lambda v:f'{v:+.3f}%'
            ci=lambda l,u:f"[{f(dec[l])}, {f(dec[u])}]"
            k=choices.get(m+'/'+d,'—')
            fam=ci('lo_family4','hi_family4') if d!='GM' else '—'
            w=O.get((m,d))
            win=f"{w['wins']}/{w['eligible']}" if w else '—'
            lines.append(f"| {m} | {DATA[d]} | {k} | {dec['control_tps']:.3f} | {dec['dl_tps']:.3f} | {dec['delta_tps']:+.3f} | **{f(dec['gain_pct'])}** | {ci('lo95','hi95')} | {fam} | {f(ee['gain_pct'])} | {win} |")
    lines+=['','## 八方法解码吞吐','', '| 方法 | 9B RB | 9B AH | 4B RB | 4B AH |','|---|---:|---:|---:|---:|']
    for a in S.EVAL:
        lines.append('| '+S.DISPLAY[a]+' | '+' | '.join(f"{R[m,d,a]['decode_tps']:.3f}" for m in S.CARDS.values() for d in S.SIZES)+' |')
    lines+=['','## 开发集选深与留题 SVIP 对照','',
            '| 模型 | 任务 | 开发最佳 k | 开发次佳 k | 相对次佳吞吐差 | 留题 DL 对 SVIP 解码增益 |',
            '|---|---|---:|---:|---:|---:|']
    for m in S.CARDS.values():
        for d in S.SIZES:
            a,b=sorted([x for x in grid if x['model']==m and x['dataset']==d],key=lambda q:-q['tps'])[:2]
            assert a['k']==choices[m+'/'+d]
            lines.append(f"| {m} | {d} | {a['k']} | {b['k']} | {pct(a['tps']/b['tps']):+.3f}% | {E[m,d,S.SV,'decode']['gain_pct']:+.3f}% |")
    lines+=['','## 相对 Best Fixed 的轮级变化','','| 模型 | 任务 | 平均深度 Fixed → DL | 交付量变化 | 轮时变化 | 达 1,024 枚 |','|---|---|---:|---:|---:|---:|']
    for m in S.CARDS.values():
        for d in S.SIZES:
            b=R[m,d,S.BEST];t=R[m,d,S.DL]
            lines.append(f"| {m} | {d} | {b['depth']:.3f} → {t['depth']:.3f} | {pct(t['tokens_round']/b['tokens_round']):+.3f}% | {pct(t['round_ms']/b['round_ms']):+.3f}% | {t['at_limit']}/80 |")
    lines+=['','## 统计说明','',
      '- 每项按总 token 除以总时间，解码扣首包，端到端含预填充。增益为 DraftLatch 吞吐除以对照吞吐再减一。双任务几何平均对两项等权。',
      '- 50,000 次按题配对重抽。RB 在角色内抽样，AH 按题抽样。四项解码主比较用 Bonferroni 98.75% 区间控制整体 95% 覆盖率。区间含零时方向未定。其余比较为探索性。',
      '- 两条模板渲染相同的 RB 题保留原样，rb_cluster.csv 将其作为同一抽样簇复核。ordering.csv 列出相对执行顺序和逐题胜数。',
      '- 每题每法一次，区间不涵盖重复测速、开发集选深或事后选任务的不确定性。两项任务源于此前已查看的留题结果，不能据此主张全任务优势。模型与物理卡绑定，勿直接合并 4090 D 主表计时。',
      '- 这是自定义吞吐实验。AR 逐 token 一致性用于同批核验，不代表基准质量分数。完整时序、轨迹、输入输出与设备身份仅在本机保存。']
    return lines
def publish(root,site,choices,grid,got):
    dst=root/'share';dst.mkdir(exist_ok=True)
    out=analyze(got,choices)
    for title,records in out.items():S.write(dst/(title+'.csv'),S.tab(records))
    S.write(dst/'dev_grid.csv',S.tab(grid))
    dev=sum((S.load(root/'01_dev'/f'gpu{g}.done.csv') for g in S.CARDS),[])
    S.write(dst/'timings.csv',S.tab([{k:r[k] for k in COLS} for r in dev+got]))
    S.write(dst/'protocol.json',dict(panel=S.PANEL,manifest=S.DIGEST,package=site['package'],versions=site['versions'],
        stages=S.STAGES,choices=choices,bootstrap=N,tau=.40,cap=1024,kmax=15,card_map=S.CARDS,
        svip={m:x['svip_threshold'] for m,x in site['models'].items()},arms=S.DISPLAY))
    if not (dst/'telemetry.json').exists():S.write(dst/'telemetry.json',loadcheck(root))
    tele=json.loads((dst/'telemetry.json').read_text())
    lines=summary(out,choices,grid)+['','## 遥测','',f"共 {tele['samples']} 次采样，多进程 {tele['multi_process_samples']} 次，采集异常 {tele['failures']} 次。详见 telemetry.json，间隔采样可能漏掉短时干扰。"]
    if not tele['samples'] or tele['multi_process_samples'] or tele['failures']:
        lines+=['','**存在未核实的测量环境，请检查本机遥测，异常解决前不要将本表作为最终结果。**']
    S.write(dst/'REPORT.zh.md',('\n'.join(lines)+'\n').encode())
    files=['dev_grid.csv','timings.csv','protocol.json','telemetry.json','REPORT.zh.md']+[q+'.csv' for q in out]
    S.write(dst/'SHA256SUMS',''.join(S.sha(dst/q)+'  '+q+'\n' for q in sorted(files)).encode())
    print('\n'.join(lines[:14]),flush=True)
def finish(root):
    S.write(root/'ANALYZED.json',dict(share=S.sha(root/'share/SHA256SUMS'),audit=S.sha(root/'QUEUE_AUDITED.json')))
