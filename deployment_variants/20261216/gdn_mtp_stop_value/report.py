"""Produce the paper tables, figures and Chinese technical report."""
from common import *
from functools import lru_cache
import html,re,base64
pieces=[]
def line(x):pieces.append(x.strip())
def f(v):
 if v in ('',None):return '—'
 t=float(v);return '0.000' if abs(t)<.0005 else f'{t:.3f}'
def tab(header,rows):
 h=header.split('|')
 b=['| '+' | '.join(h)+' |','|'+':---|'+'---:|'*(len(h)-1)]
 for row in rows:
  row=list(row);assert len(row)==len(h),(header,row)
  b.append('| '+' | '.join(str(v) for v in row)+' |')
 line('\n'.join(b))
@lru_cache(None)
def dat(name):return lines(O/(name+'.csv'))
def filt(name,**kw):return [r for r in dat(name) if all(r[x]==str(v) for x,v in kw.items())]
def one_row(name,**kw):
 a=filt(name,**kw);assert len(a)==1,(name,kw,len(a));return a[0]
def main(g,k,sc='both',cl='rotate',pa='V3'):
 return one_row('all',group=g,clock=cl,method=k,scope=sc,panel=pa)
def cell(r,fields):return [f(r[k]) for k in fields.split()]
def length(g):return g[5:]+'K'
def twog(k,fields):return [x for g in glist for x in cell(main(g,k),fields)]
def top(g,k,sc='both',price='charged'):
 return one_row('table1_rotate',group=g,method='O'+str(k),scope=sc,pricing=price if k<8 else 'reference')
def sublist(keys,fields):
 for g in glist:
  for k in keys:yield [length(g),k,*cell(main(g,k),fields)]
line('''# 什么时候值得让 MTP 再猜几枚

Qwen3.5-9B · GDN MTP Stop-Value Study · 2026 年 12 月 16 日

**建议暂缓 V5。** 允许在送验前多判断一次，确实有接近 5% 的理想提速空间。现有方法选错了大量轮次。直接学习净收益在 8K、32K 上分别比各自最强冻结基线慢 1.144% 和 0.483%。下一步最值得查的是，当前的停止判断漏掉了哪些后面还能连续接受多枚的前缀。

以下六表均为同前缀离线回放，使用既有 4090 整轮时钟，新增判断费用用旧系统实测代理。主面板共 2,852 个严格前缀，每档 64 题。主吞吐单位 tok/s，采用三次留一计时合并口径。括号中的百分数均标明对照。AR 仅列历史在线参考。每张主表摘取便于阅读的字段，链接的 CSV 包含分场景和成本细目。

## 表 1　只允许在原停止点改判一次，能追回多少

S1 是当场决定停止。S2 是提前确定最终长度，到达这个长度时重新观察。S3 已到 15 枚上限，始终保留在分母。O0–O7 能预知将会接受多少，用两次时钟选动作，在余下时钟评价。O8 和 O9 沿用先前实验各自的成本口径。''')
acts=['0','0,1','0,2','0,4','0,1,2','0,1,2,4','0,1,2,4,8','全部合法追加','理想修复早停 A3','无约束 Oracle']
tab('动作集|可选追加枚数|8K|较 V3 %|较静态 %|32K|较 V3 %|较 noearly %',([f'O{j}',a,*cell(top('speed8',j),'tps vsV3 vsStatic'),*cell(top('speed32',j),'tps vsV3 vsNoearly')] for j,a in enumerate(acts)))
line('''只加 1 枚，即使能提前知道正确答案，相对强基线也只能提高 1.088% 和 1.793%。在可选 1 枚的基础上再允许 2 枚，8K、32K 分别增加 2.480、2.096 tok/s。再允许 4 枚，又增加约 2.697、2.213 tok/s。O5 覆盖了约 72% 和 71% 的可追加收益，计算为 (O5−O0)/(O7−O0)。若以完整 Oracle 为分母，只有 26.982% 和 25.682%。O6 再提高约 1.830、1.653 tok/s，值得保留作上界，当前优先提高选对轮次的能力。

[轮换汇总](table1_rotate.csv) · [三种成本、作用位置与单次留出](table1.csv) · [按题区间](oracle_pairs.csv)

## 表 2　原始概率和追加收益预测错在哪里

2A 的 d=0 是“当前已经出错”的概率，d>0 是连续接受到 m+d。其余列给出 2B 的新增提交预测、实测及净收益误判。各行动仅用合法轮次，原始定价，三次时钟均值。''')
rows=[]
for g in glist:
 for d in [0,1,2,4,8]:
  kw=dict(panel='V3',group=g,d=d,stage=0);q=one_row('table2A',**kw,bin=-1)
  a=one_row('table2B',**kw,bin='all') if d else None
  rows.append([length(g),d,q['n'],*cell(q,'pred obs ece brier nll'),*([*cell(a,'predN trueN gain_mae'),f(float(a['fn'])*100)] if d else ['—']*4)])
tab('输入|d|前缀|预测率|观察率|ECE|Brier|NLL|预测多交|实际多交|净收益 MAE|漏掉正收益 %',rows)
line('''总体对 +4 略微高估。只看事后 L≥8 的子集，8K 预测增加 1.046 枚、实际 2.947 枚，32K 预测 0.888 枚、实际 2.817 枚。这个分组用到了结果本身。它表明大量机会集中在长链中，不能单凭这组差值断言事前存在同幅度的概率偏差。

[2A 十个概率箱与 S1/S2](table2A.csv) · [2B 七档真实 L 与符号损失](table2B.csv) · [未来长链检验](long_calibration.csv)

## 表 3　分别改变时间定价和概率

目标是在原轨迹上加一次追加判断。M0 在同一套额外计费下作为消融起点。V3 没有该模块。''')
price=[('V3','原策略'),('M0','C0 固定深度定价'),('C1','V3 实际吞吐定价'),('C2','noearly 定价'),('C3','静态调度定价'),('C4','迭代定价'),('C5','只改时间表'),('cal_temperature','温度'),('cal_platt','Platt'),('cal_isotonic','保序回归'),('cal_depth','共享深度项'),('cal_separate','分 S1/S2'),('M1','训练侧选校准器'),('cal_rho','校准加 C1'),('cal_rho_time','校准加 C1 和时间表')]
tab('策略|变更|8K|较 V3 %|32K|较 V3 %',([k,desc,*twog(k,'tps vs_V3')] for k,desc in price))
line('''C1 相对同样收费的 M0 提高 0.101% 和 0.139%，M1 只提高 0.026% 和 0.010%。在 32K，单改价格的探索性区间为 [0.030%, 0.253%]，计费后仍低于不加模块的 V3。大部分可追回收益未被校准利用。

[校准全表](table3.csv) · [含 M0/M1 的全部口径](all.csv) · [折内选择](folds.csv) · [相对 M0 的次要对比](secondary_pairs.csv)

## 表 4　直接学习净收益能否超过概率推导

Precision 表示实际追加中净收益为正的比例。Recall 表示至少有一个合法正收益动作的轮次里，成功选中正收益动作的比例。无效指追加后没有多提交 token，净收益还计入新增时间。遗憾单位为每个原始前缀的等价 token。''')
methods=['M0','M1','M2','M3','M4','M5','M5offset','M6','M7','M7c']
tab('输入|方法|吞吐|较 M1 %|净收益 MAE|Precision %|Recall %|追加中无效 %|遗憾|保住 8 枚 %',sublist(methods,'tps vs_M1 gain_mae precision recall wrong_given_extend regret_per keep8'))
line('''M0 原生存概率，M1 校准，M2 已错风险，M3 剩余长度分布，M4 直接预测新增提交，M5 直接预测净收益，M5offset 把已知成本项留在模型外，M6 联合首错，M7 成对排序，M7c 代价加权分类。M2 的净收益分数仅供诊断，行动由阈值与固定追加长度决定。M7 系列用训练侧正尺度映射，误差仅供参考。

[目标对照与分阶段明细](table4.csv) · [逐动作分辨力](action_scores.csv) · [逐前缀选择](prefix_decisions.csv.gz)

## 表 5　增加特征和模型容量的结果

下表固定 M5 比较可见信息和网络容量，再列 M3、M4 的轻量对照。S1、S2 列只改变对应场景，另一场景保持 V3，数字仍是整组吞吐。''')
feat=['M5_F0','M5_F1','M5_F2','M5_F3','M5_MLP16','M5_MLP32','M5_MLP32x32','M4_F1','M3_F1']
rows=[]
for k in feat:
 h=main(glist[0],k);rows.append([k,h['dim'],h['params'],*[f(main(g,k,s)['tps']) for g in glist for s in ['both','S1','S2']]])
tab('预测头|维数|参数|8K 联合|只 S1|只 S2|32K 联合|只 S1|只 S2',rows)
line('''线性预测头加入更多特征或扩成 MLP 均未稳定提速。8K 探索结果 M3_F1 达到 142.386，较 V3 提高 0.212%，95% 区间 [−0.129%, 0.659%]，32K 同法下降 0.264%。它未超过强基线。最优项来自多项比较，不能作为独立确认。

[全部特征与容量](table5.csv) · [各折预测头规格](specs.csv) · [校准系数和结点数](calibration_params.csv)

## 表 6　可执行方案、费用与上限

免费列仅免除本轮新增判断与 S2 重算，原有费用和追加分段仍计算。预算列为保持 V3 速度时每次新增模块可承担的微秒数，S2 重算先扣。负数意味着即使把该模块做成零耗时仍不足。''')
final=[('Fixed 最佳','fixed'),('SVIP optimized','svip-opt'),('DLoop Full Gate','dloop-full'),('Utility V2','v2'),('Utility V3','V3'),('强制步长 1','forced'),('禁止提前锁定','noearly'),('冻结静态调度','static'),('价格校准','C1'),('概率校准','M1'),('剩余接受分布','M3'),('新增提交量','M4'),('直接净收益','M5'),('联合预测','M6'),('受限上限','O5'),('完整上限','Oracle')]
ar={r['group']:r['decode_tok_s'] for r in lines(D/'AR.csv')}
rows=[['历史在线 AR',f(ar[glist[0]]),'—','—',f(ar[glist[1]]),'—','—']]
for nm,k in final:
 row=[nm]
 for g in glist:
  z=main(g,('Fixed-5' if g=='speed8' else 'Fixed-6') if k=='fixed' else k)
  row.extend([f(z['tps']),*(cell(z,'zero budget_V3') if k in ['C1','M1','M3','M4','M5','M6'] else ['—','—'])])
 rows.append(row)
tab('方法|8K 计费|免新增判断|预算 µs|32K 计费|免新增判断|预算 µs',rows)
line('''AR 使用历史在线 96 题 × 3 次的完整生成口径，不计算与回放的倍数。固定深度分别为 5 和 6。O5 和完整上限依赖未来信息，无法直接部署。

[完整主表及历史参考](table6_with_reference.csv) · [调用成本曲线](cost_scan.csv) · [各强基线的盈亏平衡点](thresholds.csv)

## 主要判断

**先研究怎样找回漏掉的长链，再判断该加多长。** 8K 上，按三次留出取平均，M5 想追加 293.667 次，计费 O5 想追加 306 次，但两者只在 140.333 次上都想追加，连长度也相同的只有 49.667 次。32K 上 M5 想追加 163 次，O5 想追加 323 次，两者同时选中 60.667 次。预测器既漏掉机会，也会在早已猜错的轮次继续消耗时间。

**按本轮门槛属于情况二。** O5 比最强冻结基线高 4.698% 和 4.827%。现有可实现方法在两档均未显示 1% 的稳定收益。没有达到进入 V5 的工程要求。先用最小探针检查新信号是否含有增量信息，暂缓完整线上复测。

## 一　数据与复算边界

主面板取 SPEED-Bench v1.1 低熵开发前缀。历史部署为 Qwen3.5-9B 原生 MTP、BF16 权重与 KV、FP32 GDN ReplaySSM、32 槽、全历史、目标及延伸各 32 路分组 Split-KV，TP1 单请求。历史两张普通 4090 的 8,064 条自由生成请求不进入本次分母。仅本地 CPU 训练小预测器及回放，不生成新文本。

冻结来源为 Oracle Lock 归档及 V3、V4 的实际代码和记录。V3 的 1,382 和 1,470 个严格前缀每个具备 15 个深度、每深度 3 个计时，共 128,340 条计时。旧面板另有 40 个非严格前缀，沿用原筛选。V4 只用具备完整时钟和严格标签的 336 和 391 个前缀，每宽度只有一次计时。其 27 和 23 道题都与 V3 重叠，不能视为独立外部测试。本轮训练和评价都包含 L<m、L=m 及 L>m。

[P0 复现](P0.csv) · [逐题折与停止事件](stops.csv) · [阶段分布](stages.csv) · [S1 不等式检查](S1_check.csv)''')
tab('面板|输入|位置|总轮|过早|刚好|已错|少交|其中 L≥8 少交',([r['panel'],length(r['group']),'S'+r['stage'],*[r[k] for k in 'count short equal over miss lost8'.split()]] for r in dat('stages')))
line('''原 V3 的选择深度、提交、原始账单、判断次数与 B0 逐条核对。forced 和 noearly 分别与 B1/B2 核对，静态轨迹从已冻结规则重建。旧 B3–B6、V2、DLoop、SVIP、A3 从原逐前缀收据复算。完整 Oracle 重新求解并核对 A9。与有历史参考的汇总最大绝对偏差小于 10⁻⁹ tok/s。B3–B6 分别为 8K 142.865、142.120、141.528、142.402，32K 142.096、141.819、141.719、141.814。

8K 过早停止 306 次，少交 1,081 枚，其中长链贡献 799 枚。32K 过早停止 323 次，少交 1,159 枚，长链贡献 880 枚。两档首选干预位置不同。''')
tab('输入|O5 只 S1|O5 只 S2|O5 联合|M5 只 S1|M5 只 S2|M5 联合',([length(g),*[f(top(g,5,sc)['tps']) for sc in ['S1','S2','both']],*[f(main(g,'M5',sc)['tps']) for sc in ['S1','S2','both']]] for g in glist))
line('''## 二　停止与继续的数学差别

令 m 为送验前已生成草稿数量，等于原 V3 最终选择的 k₀。S2 的首次锁定深度 m₀ 小于 m。到达 m 才可用补齐期间真实产生的草稿分数。每轮最多一次追加，d 取 0、1、2、4 且 m+d≤15。0 表示现在送验，正数表示补齐后直接送验。S3 没有动作，也不付停止模块费。L=15 只表示至少接受 15 枚，不在 15 之外外推。

V3 的 LOCK(k) 采用 V(k)=1+Σⱼ₌₁ᵏ pⱼ−ρ C(k)，pⱼ 表示在已见特征下连续接受到 j 的边际概率。历史 Logistic 头分别预测 L≥j，sigmoid 后沿深度取累计最小值，概率单调。V3 的 CONTINUE(b) 会先付费获得额外观察，再依据新信息决策。此前已有配对的继续价值标签。本轮冻结首次轨迹，比较追加 d 后立刻验证和现在验证的实测差，取消继续观察的选择权。变化在动作集合、学习样本和条件信息。

对同一前缀、同一条候选链、同一参考接受结果、补发规则相同且未触及终止边界的严格轮次，有 N(k)=1+min(k,L)。这样 ΔN(d)=Σⱼ₌ₘ₊₁ᵐ⁺ᵈ 1[L≥j]。逐项取条件期望得 E[ΔN|Xₘ]=Σ pⱼ。这个恒等式无需假设各位置独立。若 EOS、截断或不同验证宽度改变提交，直接按观测 N 计，不能用恒等式修补。严格面板全部实测 N 均满足等式。

当 ρ 固定、时间预测等于相同条件下的期望增量时，M0、M4、M5 有相同的最优期望价值。M3 预测 P(L−m≥j|Xₘ)，分别累加前 1、2、4 项，直接得到 E[min((L−m)₊,d)|Xₘ]。用 min(E[R],d) 代替会改变结果。M4 与 M5 共用 38 维、117 参数 Ridge。M5 对真实时间差也做回归，承担时钟噪声。M5offset 将可预测时间加回标签，预测后再扣，检验时间项对线性模型的影响。

S1 的原始 LOCK(m) 已经最大化相同概率和时间表下的 V。若代价与合法动作不变，任何追加都不应得正分。分别检查 5,068 和 9,877 个合法深度，最大增量为 −0.000286 和 −0.000049 等价 token，违反数为零。三次留一轮换会另估新成本表，M0 在 S1 分别出现 1 和 10 个改判记录，不能与原价复算混为一谈。

对 Oracle，给定合法动作集合反复选每条最大化 N−λT 的动作，更新 λ=ΣN/ΣT 至收敛。动作选用真实 N 和训练计时，评价使用留出计时，仍能预知未来接受。另报原三次均值。raw 免全部历史账单，ledger 保留原 V3 固定费用，charged 另计必要的判断和分段。O8 只保留历史账单，O9 可以同时缩短，免账单。O8 吞吐略高于 O7 源于收费差别。

## 三　控变量与统计方法

协议在读取本轮结果前冻结，SHA256 为 69611d3937c62c384ec10b325b82b5bac371f49be6c7150e3a2a1fd570fdc454。旧开发集曾用于设计方法。结果衡量开发面板上的折外回放，不承诺未见任务表现。

按原题四折，整题前缀同折。外层测试 f 用已核验的原 V3 留 f 模型。训练侧第 g 折的停止由排除 f、g 的 V3 重新产生。内层验证 v 的训练停止再排除 v，只剩一折时按原题分两半交叉拟合一级概率。历史 V3 接受头跨两个长度拟合，定价和控制器按长度分开，8K 沿用 F1、D4，32K 沿用 F12、D3。每个掩码只接触相应训练题。V3 锚点沿用已冻结三次均值，新增模型的价格、监督时钟及归一化只用允许的训练侧。外层题的留出计时只作评价。三组轮换合并总提交和总秒数，展示的计数、时间总和按轮换平均，允许小数。三次轮换不增加独立题数。

M1 从原始、温度、Platt、保序、共享深度斜率、分场景 Platt 中按内层累计吞吐选择，同分用较低 Brier，校准后重做单调投影。M2 用 Logistic 估计 L<m 的概率，内层在 0 到 1 步长 0.1 的阈值及固定 d 中选择。风险低于阈值才追加，不合法就停。M3 用四个相对深度 Logistic。M4/M5 的 Ridge 惩罚为 20，Logistic 为 5，截距免罚。M6 使用秩 2 共享线性瓶颈、三个收益和一个已错 Brier 目标，权重从 0.1、1、4 中选。M7 按真实效用差绝对值加权两两 Logistic，M7c 按误选成本加权四类交叉熵。容量对照比较相同预算的 M4/M5，并按内层结果选择目标后测试隐藏层 16、32、32×32，每个 MLP 使用相同种子 446、65 次全批更新。模型规格里的参数量指新增预测头，原有预测器和归一化统计未重复计入。

F0 取深度、前两名概率、概率差、熵、当前 log 概率。F1 加入累计 log 概率、置信度最小值、均值、方差、最大熵、最小概率差、末步变化和连续高置信度长度。F2 加入原生存向量、锁定价值和次优差、当前及首次锁定的继续价值、锁定位置、补齐长度和类型。期望剩余接受量可由上述生存向量的尾和精确恢复，本实现没有为它额外堆叠一列。F3 加入上下文、训练折时间表及各动作增量。F4/F5 仅用于已有连续记录的 V4，分别使用前一轮及最近四轮接受信息、再加目标与草稿分歧。只读已移位的历史，未串接固定前缀。

每个主要对照在原题内合并所有前缀和轮换，再整体成对重采样 10,000 次，使用百分位区间。置换同样按题交换两种方法的总提交、总时间，双侧绝对对数比，10,000 次加一修正。八个预定检验做 Holm，其他为描述性。置信区间未做同时覆盖校正。''')
def pv(v):return '<0.001' if float(v)<.001 else f(v)
tab('M5 对照|输入|提升 %|95% 区间 %|胜题 / 64|平题|题中位 %|置换 p|Holm p',([r['reference'],length(r['group']),f(r['gain']),f(r['lo'])+' 至 '+f(r['hi']),r['wins']+' / 64',r['ties'],f(r['median']),pv(r['p']),pv(r['holm'])] for r in filt('paired',primary=1)))
line('''M5 对 M1 的两组区间都跨零，不能声称优于 M1，也不能断言精确相等。对 8K 静态调度的下降通过校正。对 32K noearly，普通区间为负，八项校正后 p=0.083，证据没有达到 0.05。对原始 V3，32K 的下降通过校正。直接预测对等容量 M4 的变化为 +0.013% 和 −0.052%，未见稳定优势。

逐题删一后，M5 对强基线的变化范围为 8K [−1.252%, −0.999%] 和 32K [−0.547%, −0.412%]。去掉各档参考输出最长四分之一的题，仍分别落后 0.970% 和 0.684%。8K 的 64 题均为代码补全。32K 的 59 道补全题上落后 noearly 0.500%，另 5 道调试题落后 0.300%，后者不足以推广。没有其他领域的独立证据。

[全部配对结果](paired.csv) · [删题与任务类型](influence.csv) · [成本敏感性](cost_scan.csv)

## 四　钱花在了哪些追加上

采用 Y(d)=N(m+d)−N(m)−ρ[T(m+d)−T(m)+δ(m,m+d)]。δ 只计尚未记账的动作相关分段修正，可以是带噪声的小负值。原策略走到停止的判断和分段成本全保留。所有可判断轮次在比较动作前付出相同判断费，d=0 也付，因此共同费用从 Y 中消去，只列入总时间一次。S2 使用原概率和控制器特征时，另计到期重算。F0、F1 没有该项。F4、F5 的历史维护按连续轨迹每轮计。

历史单次控制调用代理为 89.761、91.584 µs，取原价表第一档。对应的回读、GPU 特征和预测分项约为 51、51、53 µs，存在重叠，不相加。新模型、GPU 标量回读、动作选择与切图没有本轮实机独立测量，沿用一份整体调用代理和已有分段差。不能据此断言不同网络实际耗时一样。fused 免新判断、保留 S2，zero 同时免新增判断和重算，仍保留真实分段。热路径是否能融合待测。''')
tab('输入|方法|追加轮|多交枚|有效轮 ms|空追加 ms|其余判断 ms|新增总 ms|无效占比 %',([length(r['group']),r['method'],*cell(r,'extra added useful_ms waste_ms unchanged_ms net_ms no_reward_pct')] for r in dat('cost_parts') if r['method'] in ['M0','M1','M3','M5','M6']))
line('''空追加是没有新增提交的所有追加轮，表内时间均为相对原策略增量，含各自份额的判断费。8K 的 153.333 次空追加里，121 次在决定前已经出错，其余 32.333 次刚好停在最后一枚可接受草稿。32K 对应 102.333、77.667 和 24.667 次。即使把所有已经出错的轮次挡住，仍需识别下一枚是否会错和剩余链长。

M5 只拿到 O5 新增提交量的约 26.9% 和 8.9%。前者多交 216.667 枚却多耗时 1.629 秒，后者多交 75 枚却多耗时 0.803 秒。以 V3 吞吐折现，额外提交都不足以覆盖新增时间。成本敏感性扫描将判断费从 0 调到 500 µs，共 11 档。固定动作与按内层净回收额选择是否调用的结果均已保存。后者以 S1、S2 为单位做开关，当价格过高可完全退回 V3。共同费在动作比较中抵消，单纯给所有动作加同一常数不会使 argmax 自动改变。

盈亏平衡为 10⁶ × (ΣN新 / TPS对照 − 不含新模块的总秒数) / 实际新调用数。budget 保留必要重算，budget_all 也剔除重算。负数表示免费也不足以打平。''')
tab('输入|方法|对 V3|对 forced|对 noearly|对静态|对 M0|对 M1|对 V3 含重算总预算',sublist(['M1','M3','M4','M5','M6'],'budget_V3 budget_forced budget_noearly budget_static budget_M0 budget_M1 budget_all_V3'))
line('''[追加相交与首错归因](overlap.csv) · [三类耗时](cost_parts.csv) · [逐动作时间预测](marginal_time.csv) · [额外成本门槛](thresholds.csv)

### 补充反事实　只拦住错误追加够吗

以下逐条替换 M5 的部分动作，保留原判断账单，不额外收费。它们使用未来标签，仅用于事后定位。每行都从原 M5 独立出发，不能把吞吐差相加。''')
veto=[('observed','原 M5'),('already_wrong','完美拦截已经出错'),('nothing_left','拦截所有零新增'),('fix_length_only','只调双方都想追加的长度'),('rescue_only','只找回 M5 漏掉的轮次'),('rescue_and_length','找回漏掉的轮次并修正长度'),('all_three','连同空追加一起修复')]
tab('只改动指定轮次|8K|较静态 %|32K|较 noearly %',([title,*[x for g in glist for x in cell(one_row('veto',group=g,mode=kind,method='M5'),'tps gain')]] for kind,title in veto))
line('''只拦住已经发生首错的追加，两档都只能追平强基线附近。若仅将 M5 停止而 O5 会追加的轮次替换成 O5 选定长度，其余包括错误追加全部保留，8K、32K 理想改善达到 2.151% 和 3.648%。同时修正两者均追加时的长度，两档都能达到 3% 的点估计。受限 Oracle 的独立诊断指向漏掉的延长机会。仅训练一个拒绝门难以解决问题。这里的找回同时知道该补几枚，不能全归因于二分类识别能力。

[补充反事实与题级区间](veto.csv)

## 五　长链接受、原价与估计误差

对所有 m<8 的轮次预测将达到第 8 枚这一事件。8K 的 1,099 个前缀中，原预测率 0.135、实际 0.100，校准后预测率 0.100，Brier 从 0.083 降至 0.082。32K 的 1,087 个前缀中，原预测 0.118、实际 0.117，校准后预测 0.096，Brier 从 0.095 升到 0.096。分组均值更准，也未必能把同一组内的正收益和负收益轮次分开。

原始固定深度定价的训练折平均值为 124.854 和 121.472，按训练侧 V3 实际吞吐则是 142.008 和 141.207 tok/s。原价低估一秒的机会成本，倾向给追加较宽松的门槛。32 个折与计时组合的 C4 都收敛。+4 时，原时间表对边际成本的 MAE 只有 0.065 和 0.103 ms，考虑上下文后为 0.064 和 0.101 ms。仅用该改动难以弥补接近 1 枚的新增提交预测误差。

在 +4 的合法动作中，8K、32K 真正有正收益的比例约 17.8% 和 18.2%。原方案漏掉其中 81.8% 和 98.2%，简单看符号准确率会高估效果。M5 对 +4 是否有正收益的 AUROC 为 0.699 和 0.648，M0 为 0.695 和 0.654。可见信号具有一定排序信息，但预测在零收益边界附近仍经常选错。改变学习目标本身没有稳定改善排序。M6 降低部分无效延长，却没有在两个长度上超过校准方案。

补充对照在 F2、F3 中明确添加 Σⱼ₌ₘ₊₁¹⁵ pⱼ 这一列，同折重拟合。主模型保留原输入宽度。这个检查区分隐藏在向量内的信息与线性预测器能否直接使用这项统计量。''')
tab('输入|显式尾和|维数|参数|吞吐|较原特征 %|95% 下界|95% 上界',([length(r['group']),r['method'],r['dim'],r['params'],*cell(r,'tps gain lo hi')] for r in dat('tail_feature')))
line('''### 哪类真实前缀容易误判

以下从留出计时 0 内各类误判的中位遗憾附近选取，展示同一条前缀的预测和真值。分数是等价 token，已扣边际时间。候选列表示查看哪个 d，不表示已执行该动作。''')
rows=[]
for r in dat('example_errors'):
 missed=r['kind']=='missed_long';d='4' if missed else str(int(r['k'])-int(r['m']))
 rows.append([r['id'],length(r['group']),'S'+r['stage'],'漏长链' if missed else '空追加',r['m'],r['L'],r['k'],d,f(r['pred'+d]),f(r['true'+d])])
tab('索引|输入|场景|类型|停止 m|真实 L|选择 k|候选 d|预测|真实',rows)
line('''索引 640 和 1704 来自同一道 8K 题。前者已经猜到第 5 枚，后面至少还能交 4 枚，模型选择停下。后者在第 5 枚就已出错，走到第 7 枚后模型仍追加一枚。单靠给整道题统一提高或降低追加倾向，很难同时修复这两种错误。

[病例与哈希](example_errors.csv) · [校准和长链](gain_diagnostics.csv) · [尾和补充对照](tail_feature.csv)

## 六　辅助面板及稳健性

先看相同数据、改用三次时钟均值复算的 V3。V4 迁移列使用 V3 的训练折模型，在重叠题目的留出前缀上单独评价。''')
tab('方法|8K 轮换|8K 均值|8K V4|32K 轮换|32K 均值|32K V4',([k,*[f(main(g,k,'both',cl,pa)['tps']) for g in glist for cl,pa in [('rotate','V3'),('mean','V3'),('mean','V4')]]] for k in ['V3','M0','M1','M3','M4','M5','M6','O5','Oracle']))
line('''V4 32K 的 M5 下降 4.692%。其中 reader-new-speed32-038 的前缀 3575，L 至少 15，原 k=10 时 52.536 ms，改为 11 时出现 818.418 ms。该宽度只有一次时钟，无法判定异常来源。保留此题作为主结果的一部分。按预定删题分析去掉整道题后，剩余 22 题 328 个前缀的 M5 仍低于 V3 0.351%。不能把单次极端时钟放大成稳定的算法退化。

另在 V4 内单独拟合 M5 的历史信息对照，第一阶段使用排除相应题目的 V3。历史取自原连续轨迹，只反映固定历史上的反事实，改判后的未来轨迹未再生成。下表的免新增判断还免除本轮历史维护代理。''')
tab('V4 历史探针|8K 计费|8K 免新增判断|32K 计费|32K 免新增判断',([k,*[x for g in glist for x in cell(main(g,k,'both','mean','V4'),'tps zero')]] for k in ['history_F3','history_F4','history_F5']))
line('''F4、F5 每轮维护代理为 245.939、401.551 µs。V4 32K 去掉新增判断费后 F4 比 F3 多 0.074 tok/s，8K 未复现。样本和单时钟都有限，不支持对新信息作强结论。

## 七　下一步的十五个判断

1. **V3 是否低估长链？** 在事后确定的长链上低估明显。总体 +4 却略微高估。H1 只能获得条件性支持。

2. **哪里更值得干预？** 8K 先查 S2，32K 先查 S1。按 O5 的收费口径，两个位置分别有 4.315% 和 3.460% 的相对 V3 上限。

3. **只多猜一枚够吗？** 不够，两档即使事后选对也到不了强基线加 3%。

4. **1、2、4 枚覆盖得怎样？** 能覆盖约七成延长空间。允许追加 8 枚后，理想收益才超过两档强基线的 5%。当前应先解决选错轮次。

5. **ρ 合理吗？** 作为固定深度的参考可以复现。面对更快的自适应策略，它低估时间的价值。H2 的定价部分有证据，时间表误差很小。

6. **校准有多少收益？** 相对相同收费的原概率方案，仅调 ρ 约 +0.101% 和 +0.139%，单做概率校准约 +0.026% 和 +0.010%。叠加后也未取得有工程价值的收益。

7. **净收益学习更强吗？** 两档对 M1 的点估计分别为 −0.114% 和 −0.124%，区间均跨零。H3 未获支持。

8. **新目标有独立贡献吗？** 一次性追加问题有独立的动作定义。理想条件下其期望与连续概率求和等价，改变监督方式还没有证明独立的吞吐贡献。

9. **原有特征还有多少信息？** 能区分部分轮次，尤其 8K。锁定停点、价格和模型容量后，探索性最高吞吐仍接近原 V3。现有结果无法给出信息论上限。H4 值得小范围检验。

10. **哪些样本仍难？** 已在早期猜错但预测器仍给出正收益的轮次，以及预测净收益为负却能继续接受多枚的长链。见上面的索引案例。仅看真正追加过的轮次会漏掉第二类。

11. **要投入 GPU 采集吗？** 证据支持一次有明确停止条件的小实验。现阶段没有理由投入双卡大规模采集、训练新草稿头或恢复整套线上测试。本轮未采集隐藏向量。

12. **研究哪种结构？** 建议先做低成本门控。第一步复用上一轮已提交位置的目标侧表征，同时识别潜在长链和已经出错的草稿。第二步仅在仍有机会时估计剩余长度分布，结合实测时间和 ρ 比较停止、+1、+2、+4。把是否获取额外信号本身也作为付费决策，和 M6 并行多任务头作对照。当前轮尚未执行的目标验证结果不能提前使用。

13. **进入 V5 吗？** 暂缓。即使 O5 能达到强基线加 3%，在这个动作集合和费用下理想值也未达两档加 5%。当前没有可执行候选稳定达到双档加 1%。

14. **下一轮最小实验。** 建议先用一张 4090，预先固定每档 24 道未参与选型的提示和每题至多 12 个可观察停点。无法获得新题时标为开发筛查。按题分折，覆盖 S1、S2，按发生率报告，保留 S3。只记录在送验前已存在的上一轮末位目标隐藏向量的 32 维固定投影，以及当前草稿末位向量的同维投影。预注册 F2、F2 加目标、F2 加草稿、两者都加、题内打乱投影和同容量无新信息头。严禁按真实 L 选样。沿用相同 d 和时间表，先比较等价成本条件下的排序、误追加与吞吐，再单独测拷贝和推断费用。若两档免费回放仍无 1% 的一致增益，停止扩采。若均有信号，再扩大题数、计费验证，达到预定 3% 门槛才试线上。第二张卡仅用于独立复核。上述为下一步设计，未执行。

15. **ACL 审稿风险。** 主要质疑会是监督目标等价、重复使用开发题、面板偏代码、对事后长链分组的选择偏差、旧硬件成本代理、无闭环反馈和多重选择。至少还需独立跨任务测试、等容量与等延迟对照、隐藏特征打乱与泄漏负控、同部署端到端计时、不同随机种子和长尾延迟、自然结束和输出质量核验。凭这些结果可支持一次有证据的机制诊断，算法创新和线上收益还需新证据。

## 八　图表与英文图注''')
caps=[
'Throughput of hindsight extension policies under three accounting rules. Each decision uses two timing repeats and is evaluated on the third. Acceptance outcomes remain visible to the oracle.',
'Distribution of missed acceptable drafts at immediate stops (S1) and expirations of early locks (S2). Upper panels count stops and lower panels count missed drafts. The rightmost bin pools losses of eight or more.',
'Reliability of conditional survival forecasts at the original stopping depth. Open markers indicate bins with fewer than 30 prefixes or eight prompts. The dashed diagonal denotes perfect calibration.',
'Throughput, drafts generated beyond the first error and early termination frequency as the opportunity cost of time varies. The sweep is diagnostic and does not select the test configuration.',
'Predicted versus observed incremental utility for M0, M1 and M5. Each marker represents a prediction decile of legal actions for the indicated extension. Gains are in token equivalents.',
'Extra committed tokens and cumulative time spent extending without an extra commit. Counts and times are averaged over held-out clock rotations.',
'Retention of chains reaching eight accepted drafts versus wasted drafts after the first error. Each point is one stop policy applied to the same frozen prefixes.',
'Throughput versus additional decision cost. Fixed actions preserve the terminal forecast charge. The stage gate can skip invocation based on training-side returns.',
'Remaining throughput gap to the unrestricted oracle. O5 can extend at most once by one, two or four drafts and retains all decision costs.',
'Paired throughput changes for direct gain regression relative to the predeclared controls. Bars show pointwise 95% percentile intervals from 10,000 prompt-cluster bootstrap resamples.'
]
for j,cap in enumerate(caps,1):
 line(f'![Figure {j}](figures/figure{j}.png)');line(f'**Figure {j}.** {cap} [PDF](figures/figure{j}.pdf)')
line('''## 九　复算与证据链

所有统计表由原始逐前缀记录生成。自动检查涵盖真实提交恒等式、首拒和全接收、合法深度、15 枚右删失、费用只计一次、折间隔离、未来特征置空、剥离监督后重新推断、实测子集穷举核对分式优化。EOS 边界只作为单元测试，不计入实验样本。正式结果从便携数据重新训练和复算，逐项核对模型、动作、CSV、图表数据和图像。压缩容器按解包内容比较，避免时间戳差别。

[核验清单](checks.csv) · [干净复算对比](reproduction.csv) · [命令、文件说明和版本](REPRODUCE.md) · [三位小数表](tables_3dp/table6_with_reference.csv)

所有图表数据保留完整精度用于复算。三位小数展示表另存。小于 0.001 的 p 值以原始 CSV 为准。这里的离线吞吐估计未改变后续前缀、重采样文本或衡量新模块的线上开销。''')
md='\n\n'.join(pieces)+'\n';(O/'REPORT.md').write_text(md)
# Standalone view. All passages and numeric tables originate in REPORT.md.
def inline(s):
 a=html.escape(s)
 a=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',a)
 return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',a)
def render():
 b=[];nav=[];idx=0
 for block in md.split('\n\n'):
  if block.startswith('## '):
   idx+=1;name=inline(block[3:]);nav.append(f'<a href="#s{idx}">{name}</a>')
   b.append(f'<h2 id="s{idx}">{name}</h2>')
  elif block.startswith('### '):b.append('<h3>'+inline(block[4:])+'</h3>')
  elif block.startswith('# '):b.append('<div class="mark">GDN &nbsp; / &nbsp; MTP &nbsp; + &nbsp; STOP VALUE</div><h1>'+inline(block[2:])+'</h1>')
  elif block.startswith('|'):
   h=block.splitlines();start='<div class="scroll"><table>'
   for j,row in enumerate(h):
    if j==1:continue
    tag='th' if j==0 else 'td'
    s=''.join(f'<{tag}>'+inline(k.strip())+f'</{tag}>' for k in row.strip('|').split('|'))
    cn=' class="focus"' if re.search(r'<td>(M5|O5|直接净收益|受限上限|Utility V3)</td>',s) else ''
    start+='<tr'+cn+'>'+s+'</tr>'
   b.append(start+'</table></div>')
  elif block.startswith('!['):
   label,img=re.findall(r'!\[(.+)\]\((.+)\)',block)[0]
   encoded=base64.b64encode((O/img).read_bytes()).decode()
   b.append(f'<img alt="{label}" src="data:image/png;base64,{encoded}">')
  else:b.append('<p>'+inline(block)+'</p>')
 style="""
 *{box-sizing:border-box}body{color:#183045;background:#f1f5f8;margin:0;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
 main{max-width:1140px;margin:auto;background:#fff;padding:54px 6% 96px}p{overflow-wrap:anywhere}p strong{color:#135f60}
 h1,h2,h3{line-height:1.38;letter-spacing:-.02em}h1{font-size:clamp(26px,4vw,41px);margin:.35em 0}h2{font-size:23px;border-top:2px solid #214562;padding-top:21px;margin-top:54px}h3{font-size:19px;margin-top:32px}
 .mark{color:#0b7875;letter-spacing:2px;font-size:13px;font-weight:700}a{color:#176899;text-decoration:none}a:hover{text-decoration:underline}nav{background:#f4f8fa;padding:12px 17px;margin-top:18px}
 nav div{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));font-size:14px}
 .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dee5eb}th:first-child,td:first-child{text-align:left}
 th{background:#183e57;color:#fff}tr:nth-child(odd){background:#f6f9fa}tr.focus{color:#0b5a55;background:#e0f4ef;font-weight:600}img{width:100%;height:auto;margin:42px auto 0;display:block;max-width:890px}img+p{font-size:14px;color:#46586a;margin-top:10px}
 @media print{main{padding:0}table{font-size:9px}td,th{padding:4px}tr,img{break-inside:avoid}h2,h3,img{break-after:avoid}nav{display:none}img{max-width:82%}}
 """
 b.insert(4,'<nav><details><summary>六张主表 · 分析 · 图表与复算</summary><div>'+''.join(nav)+'</div></details></nav>')
 (O/'REPORT.html').write_text('<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GDN MTP · 停止与追加价值</title><style>'+style+'</style><main>'+''.join(b)+'</main></html>')
render()
