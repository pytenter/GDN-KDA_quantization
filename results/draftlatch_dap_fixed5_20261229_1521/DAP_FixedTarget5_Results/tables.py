"""Rebuild the four main tables, paired changes and LaTeX from CSV files."""
import csv
from pathlib import Path
from itertools import chain
D=Path(__file__).resolve().parent
def read(n):
    with (D/(n+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def md(cols,rows):
    return '\n'.join('| '+' | '.join(x)+' |' for x in chain([cols,['---']+['---:']*(len(cols)-1)],rows))
def f(r,k):
    return f'{float(r[k]):.3f}'
def ci(r,key):
    return '['+f(r,key+'_low')+', '+f(r,key+'_high')+']'
def nums(r):
    return [r['model'],r['context'],f"{int(r['N']):,}"]+[f(r,'m'+str(m)) for m in range(1,5)]+[f(r,'delta14')]
a,b,c,d,pr=map(read,['auroc','brier','bootstrap','reachable_depth4','per_prompt'])
by={(r['model'],r['context'],r['scope']):r for r in c}
def br(r):
    return by[r['model'],r['context'],r['scope']]
def bootstrap(scope):
    return md(['模型','输入','AUROC 增幅','95% CI','Brier 降幅','95% CI'],
            [[r['model'],r['context'],f(r,'auroc_14_change'),ci(r,'auroc_14'),
              f(r,'brier_14_change'),ci(r,'brier_14')] for r in c if r['scope']==scope])
cols=['模型','输入','轮次','m=1','m=2','m=3','m=4']
main='\n\n'.join(['## 表 A　固定目标 AUROC ↑',md(cols+['增幅'],map(nums,a)),
                   '## 表 B　固定目标 Brier ↓',md(cols+['降幅'],map(nums,b)),
                   '## 表 C　按请求配对的首末变化',bootstrap('all')])
reach='\n\n'.join(['## 表 D　能到达第 4 次决策的轮次',
        md(['指标']+cols+['改善量'],[['AUROC ↑' if r['metric']=='auroc' else 'Brier ↓']+nums(r)
        for t in ('auroc','brier') for r in d if r['metric']==t])])
names={'all':'全部','reach4':'可达'}
steps=md(['样本','模型','输入','指标','1→2 [95% CI]','2→3 [95% CI]','3→4 [95% CI]'],
       [[names[s],r['model'],r['context'],lab]+
       [f(r,k+'_'+tr+'_change')+' '+ci(r,k+'_'+tr) for tr in ('12','23','34')] for s in names
       for k,lab in [('auroc','AUROC 增幅'),('brier','Brier 降幅')] for r in c if r['scope']==s])
def cnt(r,k):
    return ' / '.join(r[k+'_'+s] for s in ('improved','tied','declined','na'))
counts=md(['样本','模型','输入','轮次','正例','正例率','AUROC','Brier'],
       [[names[s],r['model'],r['context'],r['N'],r['positive'],
         f"{int(r['positive'])/int(r['N']):.3%}",cnt(r,'auroc'),cnt(r,'brier')] for s in names for r in c if r['scope']==s])
exceptions=md(['模型','输入','请求代号','轮次','正例','AUROC 增幅','Brier 降幅'],
             [[r['model'],r['context'],r['prompt'],r['N'],r['positive'],f(r,'auroc_delta14'),f(r,'brier_delta14')]
             for r in pr if r['scope']=='all' and r['auroc_direction']=='declined'])
latex=[r'% Requires booktabs. Add to the paper with \input{table_dap_dynamic.tex}.',
r'\begin{table*}[t]', r'\centering',r'\small',
r'\caption{Within-round prediction of accepting the same five-token draft prefix on SPEED-Bench development prompts. Each depth $m$ uses only the first $m$ confidences. Gain is AUROC$_4-$AUROC$_1$ or Brier$_1-$Brier$_4$. The 95\% intervals use 10,000 paired, stratified prompt resamples (16 prompts per row).}',
r'\label{tab:dap-dynamic}',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{@{}llrrrrrrl@{}}',r'\toprule',
r'Model & Input & Rounds & $m=1$ & $m=2$ & $m=3$ & $m=4$ & Gain & 95\% CI \\']
for kk,label,rows in [('auroc','AUROC '+r'$\uparrow$',a),('brier','Brier score '+r'$\downarrow$',b)]:
    latex.extend([r'\midrule',r'\multicolumn{9}{@{}l}{\textit{'+label+r'}} \\'])
    for row in rows:
        t=nums(row)
        t[6]=r'\textbf{'+t[6]+'}'
        latex.append(' & '.join(t+[ci(br(row),kk+'_14')])+r' \\')
latex.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
(D/'table_dap_dynamic.tex').write_text('\n'.join(latex)+'\n',encoding='utf8')


p0=md(['模型','输入','AUROC 增幅','95% CI','Brier 降幅','95% CI'],
      [[r['model'],r['context'],f(r,'auroc_14_change'),ci(r,'auroc_14'),
        f(r,'brier_14_change'),ci(r,'brier_14')] for r in read('replication_p01/bootstrap') if r['scope']=='all'])
intro="""# DraftLatch 的轮内预测能否随观测增加而改善？

**可以。在同一批轮次上预测相同的五枚接受事件时，四组 AUROC 每一步都提高，Brier 分数每一步都下降。** 从观察 1 枚到观察 4 枚，AUROC 增加 0.056–0.079，Brier 降低 0.074–0.090。四组首末差值的逐项 95% 区间均在改善一侧。

其中 9B、32K 的区分能力改善最大，AUROC 从 0.862 提高到 0.941。即使只看原停止策略允许继续到第 4 次决策的轮次，第 4 枚仍带来额外信息。该子集从第 3 枚到第 4 枚的 AUROC 提高 0.055–0.103，Brier 降低 0.032–0.037。这里评估的是预测质量，不能据此推算在线吞吐。

![固定五枚接受事件的预测曲线](figure_dap_dynamic.png)

*图 1　同一条曲线上的四点使用完全相同的轮次与标签。左图越高越好，右图越低越好。*

"""
method="""## 样本和计算方法

预测目标固定为从第一枚起连续接受至少五枚，即 Y = 1[L15 ≥ 5]。L15 是原引擎对 15 枚强制草稿的连续接受数，排除纠正或补发的目标 token。每个有效轮次都有四个分数，分别来自仅看前 1、2、3、4 枚置信度的深度专用预测头。四个头都预测同一事件，标签和评估轮次都固定。

- 主分析采用上海 P1 的历史采集记录。SPEED-Bench 8K 和 32K 各 16 道已曝光开发题，每档高低熵各 8 道。两个模型使用相同的 32 道题，共 64 个模型与请求的组合。每批共 22,888 个正式原始轮次。排除剩余输出不超过 16 枚的 237 轮，保留 22,651 轮，含 7,435 个正例（32.824%）。未按接受长度或停止决策筛除失败预测。
- 原始引擎使用 SGLang 0.5.19、ReplaySSM 32 槽、单请求、32 路目标验证和草稿延伸。检查请求归属、输入摘要、与同批 AR 的完整输出和停止原因、图执行、k=15、16 个验证位置、连续游标、无重复键、接受长度范围和置信度。有效轮的提交增量须等于 L15+1，末轮仅允许原始停止规则的裁剪。
- 使用两个模型各自的 FULL40（linearTau11）和 speed8、speed32 配置。核验 F1b、τ=0.40、最大深度 15、判断位置 1 至 14。逐头以 FP32 标准化前 m 个置信度，截断至 [−12, 12]，按原层顺序前向，执行 sigmoid、沿长度方向累计最小值，最后只读下标 4。未读取未来置信度，用缺失值替换未见后缀后结果不变。未用 F0-CF 或 F1b-CF 替代原头。
- AUROC 将正负例打分并列计作半胜。Brier 是概率与二元标签的均方误差。逐格先汇总全部合格轮次计算指标，长请求贡献的轮次更多。统计推断以整题为单位，另报逐题方向。所有变化量从未舍入的值计算。两项改善量均以正值表示变好。
- 采用 10,000 次按请求配对的百分位 bootstrap，PCG64 种子 446。P1 按采集卡和熵联合分层，每层 4 题。P0-1 按熵分层，每层 8 题。层内原样本数有放回抽样，同题所有轮次共同移动，四个深度及两个指标共享抽样权重。每格的每项比较都有 10,000 个有效重采样值。区间是逐项双侧 95% 区间，未作多重比较校正。

"""
secondary="""## 策略筛选后的条件分析

在强制 15 枚的记录中，按原 OLS 规则判断前三次是否都继续。要求预测的 p(1,3)、p(2,4)、p(3,5) 都严格大于 0.40，并用 FP32 边际效用逐项累加、平局取短的扫描再核验。P0-1 的历史旁路决策 side_k ≥ 5 与该条件在全部 22,651 轮上零冲突。达到此条件后，第 4 次判断才会执行。在这个固定子集内重新评估四个深度对同一个 Y 的预测。

共有 8,172 轮可达，占 36.078%，其中 6,474 个正例，占 79.222%。这批样本的正例率明显高于主分析，轮次也经过前三次预测筛选，不能跨表直接比较 AUROC 高低或把该占比解释为线上自然生成频率。
"""
interpret="""## 逐步变化与不确定性

全部轮次中，观察第 2 枚的 AUROC 和 Brier 增益在四组均为最大。之后仍有改善。4B、32K 的第 4 枚 AUROC 增幅大于第 3 枚，说明边际收益不一定逐步减小。

在可达子集上，四组从第 3 次到第 4 次的两项改善区间均高于零。两组 9B 的第 1→2 步、4B 8K 的第 2→3 步以及 4B 32K 的前两步 AUROC 区间跨零。尤其 4B 8K 的第 2→3 步只有 0.003，95% 区间为 [−0.071, 0.048]。汇总点估计单调，无法据此断言每次观察在所有题上都带来稳定收益。
"""
audit="""## 数据来源与验证链

| 检查 | P1 主分析 | P0-1 一致性复核 |
|---|---|---|
| 历史批次 | gdn_tau40_pred_cost_20261225_091236 | gdn_p01_gpu0_20261225_2247 |
| 位置与分片 | 上海，collect0 和 collect1 | 本地双 4090 服务器，force |
| 请求与预热 | 64 请求，排除 16 份预热轮次文件 | 64 请求，排除 8 份预热轮次文件 |
| 置信度覆盖 | c14 完整，320,432 个值 | p1b 完整，343,320 个值 |
| 模型配置 | 两份 frozen.json、cf0/1、fit0/1 和原 r2 配置均核对 | 两份 frozen.json 和对应 controller.json 已核对 |
| 正式有效轮次 | 22,651 | 22,651，仅复核 |
| 额外核验 | 原预测函数、公开分数和拟合时的历史轨迹摘要 | 原旁路决策、独立请求清单与文件摘要 |

两批的完成标志、归档校验、题单、任务清单、协议、权重以外的控制器配置、输入与轮次记录均通过检查。9B、4B 的冻结配置与指定 SHA-256 匹配，具体值见 validation.json。按匿名题号和轮次起点对齐后，两批在四个分组的接受长度、前 14 个置信度、固定目标四列 FP32 预测与可达标记摘要均相同。两批来自同一题单，不合并样本，也不把第二份记录当作独立泛化证据。两个首选来源均齐备，无需从四卡 3090 归档补取。

原公开 scores.csv.gz 使用 j=m+2。只有 m=3 与本次固定五枚目标重合。以发布仓库 adff779 对应文件的 SHA-256 校验原始分数。另算原始变目标诊断，四个深度共 90,604 个分数与历史 FULL40 逐条一致。主分析中 m=3 的 22,651 个预测与标签全部匹配，预测最大绝对误差为 0。下表专为校验保留六位。

| 模型 | 输入 | 复算 AUROC | 发布 AUROC | 复算 Brier | 发布 Brier |
|---|---:|---:|---:|---:|---:|
|9B|8K|0.959133|0.959133|0.075857|0.075857|
|9B|32K|0.926328|0.926328|0.098340|0.098340|
|4B|8K|0.954597|0.954597|0.082699|0.082699|
|4B|32K|0.927710|0.927710|0.108399|0.108399|

**核验中发现并解决的问题。** 首次对照时，公开表的匿名题号与 CSV 文件物理行号不对应。按原发布代码的卡、长度、熵与题目摘要排序恢复匿名映射后，32 个题号及逐行对照全部匹配。未更改样本、标签、分数或预测器。未找到可直接使用的专项审计包，本轮按原预测函数编写 CPU 脚本，在 P1 上逐数组对照原函数。两批处理均未调用 GPU、模型推理或训练。

**复核范围。** 原始计算按负例排序求 AUROC，并用平均秩法复核点估计和指定的重采样。额外以正例排序构建按题成对的有序计数，另用高精度求和累积每题平方误差。独立脚本从这些统计量复核两批主表、条件表、所有区间及逐题指标。公开统计量不含单轮预测值。P0-1 在本地按熵分层，首末点估计与主分析相同，区间允许不同。
"""
conclusion="""## 论文使用建议

**建议放入 ICML 正文 Table 5，作为 DAP 机制证据。** 使用两段式表格同时展示全样本 AUROC 与 Brier、四个观测深度以及首末变化区间，条件分析和逐题反例放附录。固定标签和轮次消除了不同预测位置、提前停止造成的样本变化。在同一轮中逐步观察时，DAP 对五枚前缀的区分能力提高，概率误差下降。可达子集的最后一步也有额外信息，支持保留轮内更新的设计动机。

结论限定在 32 道已曝光开发题和固定五枚事件。每格只有 16 道题，且不同 m 使用不同深度头，观测与目标之间的距离也缩短。本设计不能单独识别完整历史相对只看当前一枚的贡献，也不能证明 OLS 的因果效果、单独的概率校准改善、其他预测长度上的泛化或扣除控制开销后的吞吐提升。原论文仓库和实验记录均保持不变。
"""
summary=intro.split('![')[0]+main+'\n\n'+reach+'\n\n四组各含 16 道已曝光开发题。主表仅计 P1。P0-1 用作一致性复核。差值用未舍入的数据计算，区间为按请求配对、分层抽样的 95% 逐项区间。详见 REPORT.zh.md。\n'
report='\n\n'.join([intro.strip(),method.strip(),main,secondary.strip(),reach,'### 可达子集的首末变化',bootstrap('reach4'),
    interpret.strip(),steps,'## 逐题方向与反例',
    '以下各方向按 m=1 到 m=4 的改善 / 持平 / 下降 / 不可计算排列。全样本和可达子集均无仅含单一类别或为空的请求。',
    counts,'两模型共享提示。全样本的 64 个模型与请求组合中，61 个 AUROC 提高，64 个 Brier 均降低。下表列出 AUROC 下降的全部组合。可达子集有 8 个 AUROC 下降、4 个 Brier 上升，明细见 per_prompt.csv。',
    exceptions,audit.strip(),p0,conclusion.strip()])+'\n'
for filename,body in [('REPORT.zh.md',report),('SUMMARY.md',summary)]:
    (D/filename).write_text(body,encoding='utf8')

