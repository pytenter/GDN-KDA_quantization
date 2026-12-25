"""Generate review tables and vector figures, no chart library required."""
from plan import *
import math
def figure(effect,metric):
    # All mini panels share the same y scale. Intervals are paired against the measured 0.40.
    vals=[v[k] for (m,d,a,mt),v in effect.items() if mt==metric for k in ('lo95','hi95','gain_vs_040_pct')]
    lo=math.floor(min(vals+[0.])-.15);hi=math.ceil(max(vals+[0.])+.15)
    width=1240;height=480
    def y(v):return 59+316*(hi-v)/(hi-lo)
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       '<rect width="100%" height="100%" fill="white"/><g style="font-family:Arial,sans-serif" fill="#17313e">']
    def line(a,b,c,d,color,w=1,dash='none'):
        s.append(f'<line x1="{a:.3f}" y1="{b:.3f}" x2="{c:.3f}" y2="{d:.3f}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    def txt(x,y,label,size=13,anch='middle',color='#18333e',wt='400'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anch}" fill="{color}" font-weight="{wt}">{label}</text>')
    label='Decode' if metric=='decode' else 'End-to-end'
    txt(15,25,label+' throughput change vs. tau = 0.40 (%)',19,'start',wt='700')
    for i,(m,color) in enumerate(zip(MODELS,('#007966','#bb5717'))):
        line(838+i*198,20,865+i*198,20,color,3);txt(873+i*198,25,'Qwen3.5-'+m,14,'start')
    tick=max(1,math.ceil((hi-lo)/6))
    for c,d in enumerate(TASKS):
        x0=47+241*c
        txt(x0+99,50,NAMES[d],14,wt='700')
        def x(a):return x0+24.4*SD.index(a)
        for t in range(math.ceil(lo/tick)*tick,hi+1,tick):
            line(x0-5,y(t),x0+201,y(t),'#e0e7eb' if t else '#738691')
            if c==0:txt(x0-9,y(t)+4,str(t),11,'end')
        line(x(REF),y(lo),x(REF),y(hi),'#7b8995',1,'4,4')
        for a in SD[::2]:txt(x(a),397,f'{TAUS[a]:.2f}',11)
        for m,color,dx in [('9B','#007966',-1.7),('4B','#bb5717',1.7)]:
            prev=None
            for a in SD:
                z=effect[m,d,a,metric];p=x(a)+dx;q=y(z['gain_vs_040_pct'])
                b=y(z['lo95']);t=y(z['hi95'])
                line(p,b,p,t,color,1)
                for v in (b,t):line(p-2.8,v,p+2.8,v,color)
                if prev:line(*prev,p,q,color,2)
                s.append(f'<circle cx="{p:.3f}" cy="{q:.3f}" r="3" fill="{color}"/>')
                prev=p,q
    txt(620,425,'Marginal price (tau)',15,wt='700')
    txt(620,458,'Paired pointwise 95% bootstrap intervals, 8 units per panel. The 0.40 baseline is zero by construction. SPEED uses development prompts.',13)
    return ('\n'.join(s+['</g></svg>'])+'\n').encode()
def outputs(stats):
    r={(v['model'],v['dataset'],v['arm']):v for v in stats['rates']}
    e={(v['model'],v['dataset'],v['arm'],v['metric']):v for v in stats['effects']}
    a={(v['model'],v['scope'],v['arm'],v['metric']):v for v in stats['aggregate']}
    best={(v['model'],v['scope'],v['metric']):v for v in stats['best_observed']}
    def pc(x):return f'{x:+.3f}%'
    def mark(z):return f"{pc(z['gain_vs_040_pct'])} [{z['lo95']:+.3f}, {z['hi95']:+.3f}]"
    def gap(z):return f"{z['loss_040_vs_best_pct']:.3f}%"
    lines=['# Qwen3.5 阈值敏感性实验','','9B 与 4B 共享九个边际价格。每个模型每组覆盖 40 个已曝光样本、48 个输入，共 96 条同卡普通解码参考和 864 条投机请求。比较使用本轮实测时间。','',
           '先将 SPEED-Bench 两档按几何平均合并，再将四个基准等权汇总。绝对吞吐用两卡 token 总数除以两卡时间总和。倍率先按卡算吞吐比，再对两卡取几何平均，故直接相除表内绝对吞吐可能略有不同。整场 MT-Bench 双轮对话只算一个样本。', '',
           '## 0.40 与邻近阈值','','表中列出相对 0.40 的解码吞吐变化与逐项 95% 区间，单位为 %。末列的损失为 100 × (1 − 0.40 档吞吐 / 本样本最高吞吐)。','',
           '|模型|0.35|0.45|样本内最高点|0.40 的损失|','|---|---:|---:|---:|---:|']
    for m in [*MODELS,'both']:
        z=best[m,'four','decode']
        lines.append('| '+' | '.join([m if m!='both'else'模型等权',mark(a[m,'four','T35','decode']),mark(a[m,'four','T45','decode']),z['observed_best_tau'].replace('|',' / '),gap(z)])+' |')
    for metric,label in [('decode','解码'),('e2e','端到端')]:
        lines+=['','## '+label+'吞吐','','![阈值敏感性]('+metric+'.svg)','']
        for m in MODELS:
            lines+=['### Qwen3.5-'+m,'','单位为 tok/s。括号内为相对本轮同卡普通解码的倍率。最右列为相对 0.40 的四基准综合变化。','',
                    '|τ|'+'|'.join(NAMES[d]for d in TASKS)+'|四基准相对 0.40|','|---|'+('---:|'*6)]
            for arm in ARMS:
                cells=[]
                for d in TASKS:
                    z=r[m,d,arm]
                    cells.append(f"{z[metric+'_tps']:.3f} ({z[metric+'_xAR']:.3f}×)")
                val='—' if arm=='AR' else pc(a[m,'four',arm,metric]['gain_vs_040_pct'])
                lines.append('| '+' | '.join(['AR' if arm=='AR' else ('**0.40**' if arm==REF else f'{TAUS[arm]:.2f}'),*cells,val])+' |')
            lines+=['','|任务|样本内最高点|0.40 的损失|0.35 相对 0.40|0.45 相对 0.40|','|---|---:|---:|---:|---:|']
            for d in TASKS:
                z=best[m,d,metric]
                lines.append('| '+' | '.join([NAMES[d],z['observed_best_tau'].replace('|',' / '),gap(z),mark(e[m,d,'T35',metric]),mark(e[m,d,'T45',metric])])+' |')
            lines+=['']
    lines+=['## 阈值怎样影响解码','','表中比较相邻三档。k 是实际送验的草稿数，L 是首拒前连续接受的草稿数。每轮交付量按实际解码输出计算，含目标补发，末轮可能被截断。耗时包含在线决策。','',
            '|模型|任务|τ|平均 k|平均 L|交付 / 轮|毫秒 / 轮|判断 / 轮|补齐占比|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
        for d in TASKS:
            for arm in ('T35','T40','T45'):
                v=r[m,d,arm]
                cells=[f'{v[k]:.3f}' for k in ['mean_k','mean_L','delivered_per_round','round_ms','decisions_per_round','one_more_pct']]
                lines.append('| '+' | '.join([m,NAMES[d],v['tau'],*cells])+'% |')
    lines.append('')
    lines+=['## 解读限制','','每档任务 8 个样本，每个配置每题只计一次。每道题内各组配对，分层重采样 50,000 次，PCG64 种子 446，两个模型共享采样权重。短任务按 GPU 分层，SPEED 另按熵分层。解码去掉首包，端到端包含预填充。区间反映题间差异，无法单独估计同题重复计时波动。','',
            '最高点来自同批样本的九档比较，存在选优偏差。区间只描述各固定阈值相对 0.40 的变化，未校正多重比较。区间跨零不能证明等效，不能据此自动修改论文默认值。SPEED 使用开发题，未评测答案质量。','',
            'rates.csv 给出绝对吞吐、同卡倍率、每轮交付与时间、判断次数和补齐比例。effects.csv 给出单卡方向、逐题胜负及删一题后的范围。depth.csv 记录选深分布。aggregate.csv 分列短任务、SPEED 与四基准。best_observed.csv 给出样本内最高点和 0.40 的相对损失。']
    return {'REPORT.md':('\n'.join(lines)+'\n').encode(),'decode.svg':figure(e,'decode'),'e2e.svg':figure(e,'e2e')}
