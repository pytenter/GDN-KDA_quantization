"""Rebuild an in-progress or complete Chinese report from raw summary files."""
from pathlib import Path
import csv,json,sys,ast
from collections import defaultdict
import numpy as np
from prepare import read,file_hash
from plan import write

def table(out,title,rows,fields):
    if not rows:return
    def fmt(x):
        if x is None or x=='':return '—'
        try:
            if isinstance(x,int) or str(x).isdigit():return str(x)
            return f'{float(x):.3f}'
        except (TypeError,ValueError):return str(x).replace('|','/')
    out.extend(['',f'### {title}','','| '+' | '.join(fields.values())+' |','|'+'---|'*len(fields)])
    for r in rows:out.append('| '+' | '.join(fmt(r.get(k)) for k in fields)+' |')
    out.append('')

def load(f):
    if not f.exists():return []
    with f.open() as inp:return list(csv.DictReader(inp))
def label(rows,**spec):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in spec.items())]
def one(rows,**spec):
    items=label(rows,**spec)
    assert len(items)==1,(len(items),spec)
    return items[0]
def ref(r):return r['group'].replace('speed','')+'K'
def ratio(r):
    if not r['total_ratio']:return '无可测配对'
    ci=ast.literal_eval(r['total_ratio_ci95'])
    x=f"{(float(r['total_ratio'])-1)*100:+.3f}%"
    if ci[0] is not None:x+=f"（95% 区间 {(ci[0]-1)*100:+.3f}% 至 {(ci[1]-1)*100:+.3f}%）"
    return x+f"，覆盖 {r['prompts']} 题、{r['pairs']} 对"
def report(d,partial):
    ana=d/('interim' if partial else 'analysis')
    rows=load(d/'prior'/('partial-summary.csv' if partial else 'table1-summary.csv'))
    inventory=read(ana/'inventory.json')
    name='阶段报告' if partial else '实验报告'
    text=['# Qwen3.5-9B 成本感知 MTP 深度扩展 · '+name,'',
          '上海普通 RTX 4090，SGLang，TP1，单请求。目标 GDN 递归状态为 FP32，KV 为 BF16。目标验证及草稿延伸使用 32 路分组 Split-KV，保留完整历史。正式自由生成允许 EOS，最多 4,096 个输出 token。原在线实验使用 GPU0。新在线实验第一轮在 GPU1，第二轮在 GPU0，第三轮在每档内按题号哈希划分给两张卡。每个题号与重复轮的全部策略及两档上限共用同一张卡，AR 复用同轮同题记录。按卡拆分见 [设备内汇总](online/device-summary.csv)，完整性见 [核验清单](online/dual-verified.json)。','',
          '分开统计同前缀分支、自由生成和同输出子集。主吞吐使用提交总量除以总墙钟秒数。自由生成从收到首个非空包起计，不含该包 token。固定前缀试验计入完整一轮，去除快照恢复和诊断。配对区间按提示整体重采样 10,000 次。']
    if partial:text+=['','**本文件是阶段快照。** 下表只统计完成收据，采集顺序不保证代表性。暂不据此确定最佳深度或选取测试参数。']
    text+=['','## 运行核验','']
    for stage,item in inventory.items():
        z=item['counts']['counts']
        text.append(f"- {stage} 已验证 {z['rounds']:,} 次 GPU 分支计时，8K 有 {z['speed8']} 个前缀，32K 有 {z['speed32']} 个。严格一致 {item['strict']} 个，单列 {item['excluded']} 个。归档轨迹校正 {z['interventions']} 次，提前合并保护 {item['guarded']} 次。")
    text+=['','归档校正只用于重建已提交文本。计时分支各自真实提案与验收。统一参考使用同一候选链的最大宽度结果。将重复不稳定、候选不嵌套、统一参考不符、接受非单调及终止边界分别标记。全样本与严格子集见 [复算表](analysis/3-all-vs-strict.csv)，差异见 [逐轮记录](analysis/disagreements.csv)。']
    if rows:
        text+=['',f"表 1 采用完成整个阶段的 {sum(int(r['requests']) for r in rows):,} 条请求。AR 是独立普通解码。Hibana、SVIP 和 DLoop 为推理期适配，DLoop 只用分组置信度门控，未进行 loop-aware 训练。"]
        table(text,'表 1 · 原始 Utility-v1 在线实验',rows,dict(panel='面板',group='输入',method='方法',requests='请求',tok_s='tok/s',mean_k='k',accepted='接受/轮',committed='提交/轮',decisions='判断/轮',round_ms='ms/轮',graph='图覆盖',eos_rate='EOS 比例'))
    ring=load(ana/'2-ring.csv')
    depth=load(ana/'3-fixed.csv')
    m=load(ana/'4-marginal.csv')
    oracle=load(ana/'5-oracle.csv')
    confidence=load(ana/'6-confidence.csv')
    if not partial:
        assert sum(int(x['requests']) for x in rows)==5376 and len(ring)==14 and len(depth)==30
    table(text,'表 2 · 同前缀同输出的槽位对照',ring,dict(group='输入',k='k',matched='前缀',W16_ms='W16 ms',W32_ms='W32 ms',W16_tok_s='W16 tok/s',W32_tok_s='W32 tok/s',delta_pct='W32 相对变化 %'))
    text+=['','槽位对照要求前七档候选与提交均可比。各深度的低延迟槽位见 2-ring.csv。k=8 起 W16 不满足 2(k+1) 的物理保留条件。表 3 统一用 W32，独立 k=0 参考列在表 1 的 AR 行。不同输入来源和物理卡的 AR 不用于计算配对比值。']
    table(text,'表 3 · 严格前缀固定深度',depth,dict(group='输入',k='k',positions='送验位置',prefixes='前缀',tok_s='tok/s',accept='接受/轮',wall_ms='ms/轮',full='全部接受比例'))
    table(text,'表 4 · 多一枚草稿的边际收益',m,dict(group='输入',extra='位置',gain='多交前缀',unconditional='概率',conditional='条件概率',proposal_ms='提案 Δms',verify_inclusive_ms='验证 Δms',wall_delta_ms='整轮 Δms',net_tokens='净 token 当量'))
    text+=['','净当量按前七档最佳固定吞吐给额外时间计价。分项 GPU 时间来自独立诊断，GDN 含检查点合并，验证含提交，嵌套区间不能累加。']
    table(text,'表 5 · 事后收益空间',oracle,dict(group='输入',Kmax='深度上限',best_k='最佳 k',fixed='固定 tok/s',prompt_oracle='逐题上限',round_oracle='逐轮上限',round_gain_pct='提升 %',cap_rate='触顶比例'))
    table(text,'表 6 · 信心与接受尾部',label(confidence,given=0),dict(group='输入',lo='下界',hi='上界',count='前缀',P5='到5',P7='到7',P9='到9',P10='到10',P12='到12',P15='到15',mean_oracle_k='平均事后 k'))
    text+=['','表 6 的置信度为前三枚概率的乘积，最后一档包含 1。附表中 given=3、7 分别表示已接受前三枚、前七枚的条件分布。事后策略按总提交/总时间优化，不具备在线可用性。']
    text+=['','## 原算法核验','',
        '历史两份 JSON 已重新生成并逐字节核对，见 [核验记录](v1/verified.json)。终止效用为 1 加连续接受概率之和再扣除 ρT。T 和额外检查时间均以秒计量，ρ 的单位为 token/s。每条动作链只收一次整轮费用，每次额外观察另收一次检查费。对相同已观察前缀，已发生的提案成本在备选动作间相同，因而无需再次扣除。首查费是常数，计算吞吐时计入。','',
        'v1 的训练标签逐层用较晚时点选中动作的实测效用，接受预测按题交叉拟合，继续价值回归在同一训练行上选动作，存在选择乐观偏差。终止项先 sigmoid，再 cummin 得到连续接受概率。真实在线控制器只能看已经提出的草稿，使用 FP32 图上计算和单个标量回传。离线的常数费用没有完整描述上下文增长、图分段形状、后端切换与同步重叠。对照成本只计墙钟一次，不能把 GPU 时间与等待它的 CPU 时间相加。','',
        'A 为冻结原法。B 只把终止动作的接受量换为真值。C 用事后继续价值和原预测的终止分数比较。D 已知每个动作全部收益。E 禁用继续。F、G、H 只允许继续 1、2、3 枚，复用原始预测权重。B、C 是混合信息诊断，不构成可部署上界。D 仍支付首查费用。']
    table(text,'冻结策略诊断',load(d/'v1/upper_bounds.csv'),dict(group='输入',method='版本',N='前缀',tok_s='tok/s',k='平均 k',checks='判断',control_ms='控制 ms'))
    agg=defaultdict(list)
    for z in load(d/'v1/7-8-ablation.csv'):agg[z['group'],z['method']].append(z)
    abr=[]
    for (g,me),v in agg.items():
        abr.append(dict(group=g,method=me,rate=sum(int(r['tokens']) for r in v)/sum(float(r['seconds']) for r in v),
               **{f:np.mean([float(r[f]) for r in v if r[f]]) for f in ['avg_k','commit','checks','wasted','control_ms','oracle_fraction']}))
    table(text,'表 7–8 · 历史冻结前缀的三种子消融',abr,dict(group='输入',method='方法',rate='tok/s',avg_k='平均 k',commit='提交/轮',checks='判断',wasted='浪费',control_ms='控制 ms',oracle_fraction='捕获比例'))
    table(text,'表 9 · 模拟单次检查成本，历史测试集',label(load(d/'sensitivity/historical/9-simulated-price.csv'),method='Utility-v1'),dict(group='输入',simulated_ms='模拟 ms',checks='检查次数',interval='间隔',avg_k='平均 k',tok_s='tok/s',improvement_pct='相对固定 %'))
    text+=['','同前缀比较中，恢复终止动作的真实接受量比只替换继续价值带来的提升更大。仅比较 C 和 A 时，两档按题区间均跨零。取消继续观察会降低吞吐，但固定间隔 1 的简单规则在历史消融中超过学习继续价值的版本。检查频率确实随模拟成本提高而下降。这里的敏感性结果不代表新测的硬件延迟。']
    if not partial:
        details(text,d,oracle,confidence)
    if not partial:
        receipt=read(d/'online/dual-verified.json')
        assert receipt['requests']==9408 and receipt['paired_prompt_repeats']==384
    (d/('PROGRESS.md' if partial else 'REPORT.md')).write_text('\n'.join(text)+'\n')

def details(text,d,oracle,confidence):
    original=load(d/'prior/table1-statistics.csv')
    text.extend(['','## 原假设的独立复核',''])
    for r in original:
        if r['candidate']=='utility' and r['scope']=='all' and r['reference'] in ('fixed5','svip-opt','interval'):
            text.append(f"- {ref(r)} {r['panel']}，Utility-v1 相对 {r['reference']} 为 {ratio(r)}。")
    text+=['','## 全新题目的在线结果','',
           '每档保留 64 条独立题、3 次重复。固定种子 446 部署，开发集选参使用 446、953、2145 三个训练种子按提示交叉拟合。开发最佳深度与固定 3、5、7 重合时复用同一条记录。AR 共用单独的三次计时；7 档只有 3/6 可合法分组。v1 在新前缀上按原方法重新拟合，其历史冻结分数只在上面的原实验中出现。']
    curves=[];supports=[]
    for M in (7,15):
        sub=d/'online'/f'k{M}'
        out=load(sub/'new-summary.csv')
        assert out and all(int(x['requests'])==192 for x in out)
        table(text,f'在线上限 {M}',out,dict(group='输入',method='策略',tok_s='tok/s',lo='下界',hi='上界',ttft='TTFT s',elapsed='整题 s',tpot_ms='TPOT ms',mean_k='平均 k',committed='提交/轮',decisions='判断/轮',graph='图覆盖'))
        comp=load(sub/'new-statistics.csv')
        for r in comp:
            if r['candidate']=='v2' and r['reference'] in ('svip-opt','interval','utility','dloop-full','dloop'):
                text.append(f"- {ref(r)} {r['scope']}，v2 相对 {r['reference']} 的差值 {ratio(r)}。")
                if r['scope']=='all' and r['reference'] in ('svip-opt','interval','dloop-full'):
                    band=ast.literal_eval(r['total_ratio_ci95']) if r.get('total_ratio_ci95') else [None,None]
                    supports.append(band[0] is not None and band[0]>1)
        cfg=read(d/'fit'/f'k{M}'/'controller.json')
        for g,v in cfg['groups'].items():
            for name,speed in v['validation'].items():
                if name.startswith(('period-','once-')):continue
                curves.append(dict(cap=M,group=g,candidate=name,development=speed,
                     delta=100*(speed/v['validation']['v1-extension']-1),chosen='✓' if name==v['winner'] else ''))
    table(text,'开发集按题外折表现',curves,dict(cap='上限',group='输入',candidate='方法',development='tok/s',delta='相对 v1 %',chosen='选中'))
    matrix=load(d/'cross-analysis/matrix.csv')
    table(text,'按原在线轨迹交叉回放', [r for r in matrix if r['scope']=='original-stable' and r['method'] in ('fixed5','svip-opt','dloop','utility')],
          dict(group='输入',source='轨迹来源',method='评估策略',n='前缀',tok_s='tok/s',utility_ratio='v1 相对倍数',low='下界',high='上界'))
    text+=['','## 研究问题','']
    for g in ('speed8','speed32'):
        horizon=[one(oracle,group=g,Kmax=k) for k in (7,15)]
        a,b=horizon
        refhigh=one(confidence,group=g,given=0,lo='0.99')
        text.append(f"- 问题 1–4，{ref(a)}。最大深度 7 和 15 时最佳固定 k 分别为 {a['best_k']}、{b['best_k']}，固定吞吐变化 {100*(float(b['fixed'])/float(a['fixed'])-1):+.3f}%。相对固定的逐轮事后空间从 {float(a['round_gain_pct']):.3f}% 到 {float(b['round_gain_pct']):.3f}%。前三枚联合置信度至少 0.99 的 {refhigh['count']} 个前缀，连续接受至少 10 枚的比例为 {refhigh['P10'] or '不可估计'}。")
    text+=['- 问题 5–7。冻结轨迹上有用的是获取新观测，判断是否有必要学习间隔还必须对比简单固定间隔。上文按题区间若跨过 0，离线与自由生成中的排名变化不能解释为稳定执行改进。交叉矩阵隔离了轨迹来源和当前动作，生成任务按总 token 加权，长回答的权重更大。']
    for g in ('speed8','speed32'):
        for M in (7,15):
            def delta(method):return float(one(curves,group=g,cap=M,candidate=method)['delta'])
            text.append(f"- 问题 8–9，{g} 上限 {M}。相对基础 Ridge，Advantage {delta('advantage'):+.3f}%，继续价值交叉拟合 {delta('value-oof'):+.3f}%，单次校准 {delta('rho-once'):+.3f}%，迭代校准 {delta('rho-iterated'):+.3f}%。这些是开发集筛选结果，不证明全局收敛或测试集增益。")
    robust=all(supports) and len(supports)==10
    text+=['- 问题 10。模拟每次检查价格增加会减少 v1 的平均检查次数。各方法的盈亏平衡由 sensitivity 下的 9-simulated-price.csv 给出。',
           '- 问题 11。'+('两档主基线配对区间均支持正增益。' if robust else '尚未在所有输入档和强基线上建立一致的正收益。')]
    for r in label(load(d/'online/k15/new-statistics.csv'),scope='same-output',candidate='v2'):
        if r['reference'] in ('dloop-full','svip-opt','utility'):
            text.append(f"- 问题 12，{ref(r)} 输出相同子集，v2 相对 {r['reference']} 为 {ratio(r)}。")
    text+=['- 问题 13–14。见 [文献核对](RELATED_WORK.md)。成本指导的长度选择、接受预测和迭代校准均有先例。值得检验的窄问题是轮内多步再观察与直接预锁深度的联合决策，贡献取决于消融和真实执行收益。没有证据支持宣称首次提出。',
           '- 问题 15。'+('可考虑独立跨环境验证，当前没有跨硬件结论。' if robust else '先保留 GDN 单卡范围，优先定位预测与执行损失，再考虑迁移。')]
    for m in (7,15):
        assert read(d/'fit'/f'k{m}'/'latency-done.json')['hash']==file_hash(d/'fit'/f'k{m}'/'latency-models.csv')
        assert (d/'sensitivity'/str(m)/'9-simulated-price.csv').is_file()
    assert len(list((d/'figures').glob('*.pdf')))==10
if __name__=='__main__':report(Path(sys.argv[1]),'--partial' in sys.argv)
