from facts import *
import json
def chartset():
 blocks=[]
 for r in lines(O/'captions.csv'):
  n0=int(r['figure']);img=f'figures/fig{n0:02d}'
  blocks+=['![Figure '+str(n0)+']('+img+'.png)','**Figure '+str(n0)+'.** '+r['caption']+' [PDF]('+img+'.pdf)']
 return blocks
def paired_name(x):
 return three(x['diff'])+' ['+three(x['lo'])+', '+three(x['hi'])+']'
def support():
 out=[]
 out+=['## 如何判断模型看到了新信息','主要检验以追加机会为正例。AP 是逐阈值平均精度，能反映正例少时有没有把有价值的位置排到前面。AUROC 衡量任取一个正例和负例后的排序。两者都不能直接等同于速度。下表按整道题做 10,000 次配对重采样，保留三次时钟轮换的关联。双侧置换检验按题交换两套预测，Holm 在预登记的 12 项内校正。区间是单项 95% 区间。']
 out.append(table('输入 对比 AP差值及区间 胜题/有效题 逐题中位差 Holm校正p',[[short(r['group']),r['method']+' − '+r['ref'],paired_name(r),r['wins']+'/'+r['prompt_valid'],r['median'],r['holm']] for r in lines(O/'hypotheses.csv')]))
 out+=['### 置信度相近的位置','按 m、S1/S2、题型、输入档和概率箱精确限制，Top-1 概率差小于 0.05。再按概率、累计对数概率、上下文、熵、概率差和 V3 价值的预设尺度算距离，保留距离不超过 4 的最近不重复配对。配对选择不使用标签。只有两端标签不同才能检查排序。以下为第一个保留时钟的标签、三次预测均值。二分类稀疏的箱见 table4.csv 的 unstable 标记。']
 def subset(g,who,key):return row('matching',g,relation=who,method=key)
 out.append(table('输入 配对 共几对 标签不同 H2排序命中 H3 H4 H5 H8 H9',[[short(g),title]+[int(subset(g,who,'H5')[k]) for k in ('pairs','discordant')]+[subset(g,who,k)['rank_acc'] for k in ('H2','H3','H4','H5','H8','H9')] for g in glist for who,title in [('within','同题'),('between','跨题')]]))
 out+=['### 历史、token 和残差','历史接受长度仅用归档上一次和此前至多 8 轮的已提交记录。token 对照包含已见 token 的低位哈希、数字、标点、换行、缩进、关键字、近期重复和二元片段。打乱对照在训练侧和测试侧各自进行，不跨边界。条件分箱的单例保持原样，另报全局乱序。']
 out.append(table('输入 对照 AP差值及区间',[[short(r['group']),r['method']+' − '+r['ref'],paired_name(r)] for r in lines(O/'controls.csv')]))
 out.append(table('输入 残差相关 基础Brier 加残差后Brier AP变化',[[short(g)]+[np.mean([float(r[k]) for r in get('residual',g)]) for k in ['residual_corr','base_brier','adjusted_brier','delta_ap']] for g in glist]))
 out+=['### 哪种表示能识别长链和已发生的错误','各列为按题折外 AP，按三个保留时钟求均值。+1/+2/+4/+8 要求该深度可达。绝对 12 列只在 m<12 的同深度分层内计算，按可区分正负的层有效位置数加权。绝对 8、15 见 controlled_depth.csv。错误列只含仍可追加的位置。']
 out.append(table('输入 特征 推荐为正 追加1 追加2 追加4 追加8 绝对12 已出错 净收益MAE',[[short(g),k]+[curve(g,t,k) for t in ('T2','T3p1','T3p2','T3p4','T3p8')]+[curve(g,'T3a12',k,'depth_adjusted_ap'),curve(g,'T4',k),perf(g,k)['mae']] for g in glist for k in ('H2','H3','H4','H5','H6','H8','H9')]))
 out+=['全路径风险另用当前能读到的基础置信度、上下文、阶段、深度和同折 16 维 PCA。判断点、LOCK 补齐与最终停止有重叠，不加总。高置信度指 Top-1 概率至少 0.95。']
 out.append(table('输入 范围 样本 正例 置信度 加草稿 加目标 加两者 随机',[[short(g),label]+[int(float(row('risk',g,scope=s,method='base')[k])) for k in ('n','positive')]+[risk(g,s,k) for k in ('base','draft','target','joint','noise')] for g in glist for s,label in [('all_stop','含上限的所有停止'),('check','判断点'),('fill','锁定后补齐'),('high95','高置信度')]]))
 out+=['### 维度、随机种子与模型容量','只比较预登记的 16、32 维筛选档。每个来源分别降维。随机投影和单隐层模型按三个种子列范围，其他方法按固定训练过程列点估计。监督投影在训练折内用标签与输入的交叉协方差构建低维空间。H7 的对齐矩阵只从训练行的标准化投影学习。']
 labels=[('联合 PCA16',['H5']),('联合 PCA32',['H5_32']),('两路简单统计',['Hstat']),('监督投影',['Hsup']),('随机投影16',['Hrp16'+x for x in ('','_917','_2026')]),('随机投影32',['Hrp32'+x for x in ('','_917','_2026')])]+[(k+' MLP'+str(w),[k+'_ml'+str(w)+'_'+str(sd) for sd in (446,917,2026)]) for k in ['H2','H5'] for w in [16,32]]
 def span(g,names):
  a=[float(perf(g,m)['ap']) for m in names];return three(min(a))+' – '+three(max(a)) if len(a)>1 else three(a[0])
 out.append(table('方法 8K_AP 32K_AP',[[desc]+[span(g,names) for g in glist] for desc,names in labels]))
 return out
def evidence():
 out=['## 复核路径与资源边界','本轮只在上海 GPU 0 使用普通 NVIDIA GeForce RTX 4090，TP1、batch 1。GPU UUID、驱动、版本和启动参数见 execution.json 及 input/logs。Qwen/Qwen3.5-9B 的冻结版本为 c202236235762e1c871ad0ccb60c8ee5ba337b9a。SGLang 0.5.19，PyTorch 2.9.1+cu128，BF16 权重与 KV，24 层 GDN 的 FP32 主状态以 32 槽 ReplaySSM 更新。目标验证和 MTP 延伸均为 32 路分组 Split-KV，部分和及归并走 FP32，历史完整。提议深度 1 至 15 对应 2 至 16 个验证位置。','### 一行隐藏向量如何对齐','设 t 为已经提交的锚点位置。目标第 31 层最终残差做 RMSNorm 后，位置 t−1 的读出预测锚点。eagle_worker_v2.py 在上一轮验证返回后给 MTP 传递 logits_output.hidden_states，以 accept_lens−1 取回有效行。MTP 将锚点 embedding 和上一位置目标向量分别归一化，拼接后经 fc 和单层 decoder，最后归一化并乘共享输出头，给出第 1 枚提议。后续每步复用前一 MTP 输出及对应 token。HD_j 预测第 j 枚，模型输入为第 j−1 枚，位置表按 NEXTN 的移位规则记录。','HT 指上一轮产生的目标向量。HN 指 MTP 最终残差相加后、归一化前的向量。MTP 归一化后的向量和目标向量分开建模。GDN 矩阵、卷积缓存和注意力 KV 只用于校验恢复。完整目标对当前候选的隐藏表示必须等下一次验证才会得到，不能提前作为特征。Graph 可以在下一次重放时覆盖 logits、输入及输出缓冲，采集版在预测后、目标验证前立即保留所需行。','### 原始收据和排除','每个位置连续恢复旧轨迹，检查题面、前缀、锚点、实际候选与输出、环游标、全部递归快照及每个 KV 缓冲的 25 个逻辑页。恢复检查覆盖可变候选尾槽和历史页表，未对每个历史 KV 字节做哈希。资格检查覆盖两档各 4 题和 12 个位置，每个前缀实际走 15 种宽度。开启与关闭采集的 360 对分支在候选、接受、提交和状态游标上全部匹配。遮掉未来信息后，24 个分折与计时组合的门控和动作均无变化。主采集对每个位置再走最宽分支。哈希不一致时在本轮重新执行 15 档各 3 次，保留纠正与提交结果及独立标签。']
 out.append(table('输入 采集 旧快照变化 旧跨深度差异 严格进入 题数 折0 折1 折2 折3',[sizeinfo(g) for g in glist]))
 out.append('缓存快照包含中间工作区，早期轮次的摘要变化未证明模型的数学状态不同。即使候选和输出相同，也不把这些位置的旧成本直接嫁接给新表示。81 个摘要变化和 17 个旧跨深度差异有 1 个重合，共排除 97 个位置。表内受限样本与 P0 的完整面板保持分开。以下将新标签中可核对的早期位置加回做独立敏感性检查，保持分类器不变，完全不使用新采集时间。')
 out.append(table('输入 任务 特征 增补个数 主AP 加回后AP',[[short(r['group'])]+vals(r,'task method')+[int(r['additional'])]+vals(r,'primary_ap combined_ap') for r in lines(O/'early.csv') if r['method'] in ('H2','H5')]))
 out+=['### 数据隔离与成本定义','固定 V3 停止点 m，S1 为当场停止，S2 为提前锁定后补到 m，S3 为达到 15。S3 保留在吞吐分母，不能追加。一次只允许 d 为 0、1、2、4 且 m+d≤15。收益将提交增量减去按训练折价格折算的时间增量和分段费用。原判断、S2 的预测刷新与本轮额外判断按触发次数统一记费。受限理想策略选择训练折价格下净收益最高的合法动作。旧 O5 使用分式总吞吐定价，32K 上可相差约 0.002 tok/s。','每题先冻结 32 个内部位置，距结尾至少 16 个 token，只根据可恢复位置的覆盖量选题。题型以代码补全为主，跨任务推断受限。四折按题划分。外层训练集中的每个题又通过排除自身折和外层测试折的 V3 与 M5 得到停止和非零推荐。PCA、线性探针、标准化、对齐和动作阈值只在外层训练题上产生。阈值是训练题内的净效用最大点，有拟合风险。S3 无须在线调用。冻结三次实测时间，取两次做选择、另一次做评价后互换。原始 V3 的停止位置和成本表固定。','H2 包括已有 V3 预测、当前概率、累计统计和成本特征。主要探针为正则逻辑回归和岭回归。约束组通过打乱向量、随机特征和相同宽度控制容量。R6 与 R7 使用具体推荐动作是否赚钱的分类概率，R8 用机会分类加非零长度回归，R9 直接选择估计收益最大动作。只干预 S1、只干预 S2 和全部干预的结果见 table5.csv。原版计时来自同机 GPU 1，探针采集与成本来自 GPU 0。回放只能估算停止策略，未把它部署为改变生成的在线系统。']
 return out
def systems():
 out=['## 控制器的实际开销','以下成本来自另一轮独立开关实验。对每档选 4 道题，每题 4 个真实停止点，覆盖折和深度，32 个前缀分别预热后交错执行关闭、线性、单隐藏层 16 单元三种路径各 10 次，共 960 次整轮。候选、状态游标、接受、提交须与同前缀参考一致。额外控制器从真实 GPU 向量出发，在目标验证前计算动作，回读一个标量。主循环保持原验证宽度，动作仅做旁路记录。重复开关差测的是开销，不能当成改变生成路径后的实测吞吐。']
 points=[]
 for g in glist:
  for typ,label in [('matched','linear'),('matched','mlp'),('component','full'),('component','project'),('component','project32'),('component','scalar'),('component','graph')]:
   r=row('cost_stats',g,depth='all',kind=typ,part=label)
   points.append([short(g),label]+vals(r,'wall_us wall_us_p90 wall_us_p95 gpu_us gpu_us_p90 gpu_us_p95'))
 out.append(table('输入 路径 墙钟µs P90 P95 事件µs P90 P95',points))
 out.append('前两行按方案报告完整真实轮相对关闭状态的配对增量，可能包含排队及硬件波动。full 单独重复测已驻留的向量复制、Graph 重放和读回一个动作。project 为两路各 16 维，project32 为两路各 32 维。scalar 为单独读回，graph 为单独重放。事件区间会包含流中等待主机的空隙。不同项可能重叠，不相加。整轮比单独调用多出了约 1.2 ms。gpu/shadow.py 的 callback 在目标验证前用 .item() 读动作，可能让主机等待尚未完成的草稿计算。未做只同步的独立对照，不能把全部差额归因于回读或投影。')
 out.append(table('输入 方案 前缀 开关差µs 关闭ms 启用ms 单独分配KiB 峰值增量KiB 最大概率误差',[[short(g),k,int(r['prefixes']),r['wall_us'],float(r['pre'])/1000,float(r['post'])/1000,max(int(x['allocated']) for x in al)/1024,max(int(x['added_peak']) for x in al)/1024,'%.2g'%max(float(x['error']) for x in al)] for g in glist for k in ('linear','mlp') for r in [row('cost_stats',g,depth='all',part=k,kind='matched')] for al in [get('cost_alignment',g,mode=k)]]))
 out.append('R7 的单个二分类头有 78 个系数。实际计时的线性路径同时计算 10 个输出，共 780 个系数，MLP-16 路径为 1,418 个。两路各 16 维的投影另有 131,072 个固定系数。32 个前缀的线性和 MLP 控制器均与对应折外动作一致，最大概率绝对差小于 0.000001。额外显存按 PyTorch 分配器记录。采集缓冲及已预备的 H2 和 M5 推荐长度，两边共同保留。测得的分配量包含两套探针和诊断用的 32 维矩阵。表 6 采用配对开关差中位数、单独完整调用中位数和零三者的最大值作为计费，另有原始开关差、仅投影、零新增和保守成本。保守档取 P95 与两倍计费的最大值。每次合法判断均付费，包含决定停止的调用。S2 的原预测刷新、M5 的费用和追加分段费用仍按原账单保留。R8、R9 只作同一费用的敏感性回放。')
 out.append(table('输入 政策 零新增 仅投影 原始配对开销 计费后 保守档 最快冻结余量µs',[[short(g),tag]+[row('table5',g,scope='both',policy=tag,cost=k)['tps'] for k in ('zero','projection','observed','deployed','conservative')]+[row('table6',g,policy=tag,scope='both')['vsBestFrozen_us']] for g in glist for tag in ('R7','R8','R9')]))
 out.append(table('输入 方案 对照 相对差% 置信下界 上界 胜题 中位差% Holm校正p',[[short(r['group'])]+vals(r,'policy ref gain lo hi')+[int(r['wins'])]+vals(r,'median holm') for r in lines(O/'speed_tests.csv')]))
 return out
def summary():
 r=core();out=['# 目标和草稿的隐藏向量能帮 MTP 决定是否再猜吗？','**结论　暂缓完整 V5。** 32K 有弱信号，8K 的方向相反。两档都没有通过预登记的增量信息检验。现有结果足以决定研发优先级，不能排除所有隐藏表示的价值。','Qwen3.5-9B · 上海普通 RTX 4090 · 单请求 · 2026 年 12 月 16 日。原开发面板用于定位损失，新试验按 32 道题做折外分析。所有策略吞吐均为同前缀回放估算，GPU 实测用于验证取值和估算控制器成本。','**怎样读表**　先看有没有机会，再看预测器能不能找出来，最后看收益够不够支付计算成本。题内位置相关，独立样本量每档只有 16 题。AP 越高越好，0.02 的差值相当于 2 个百分点。']
 out+=['## 表 1　原 M5 损失在哪里','原面板共 2,852 个严格前缀。B 只知道存在好动作，长度仍交给 M5。C 只判断 M5 推荐的非零追加长度值不值得。D 保留实际追加集合，绝不允许退回零。',r[0],'8K 平均有 306 个机会，M5 追加 293.667 次，交集 140.333 个，长度也选对 49.667 个。32K 对应为 323、163、60.667、19.333。小数来自三次留一轮换。即使追加总数接近，追加对象也可能差得很远。']
 out.append(table('输入 错过机会 误追加 长度选择 共同判断费用',[[short(g)]+vals(p0row(g,'A'),'missed wasted length_loss fees') for g in glist]))
 out.append('损失按每档固定 V3 吞吐折算成等价 token。选择时只用另两次时钟，损失按留出时间核算。费用是独立成本项，不应再从两种都已付费的策略差值里重复扣除。任何百分比都由总提交数与总秒数重新计算。')
 out+=['## 表 2　停止时可以看到什么','HT 是已经生成的目标向量，HD 是用于预测当前草稿的 MTP 向量。read_d 与 read_t 的计时包含转成 FP32 的成本。零字节表示没有为了这个特征加缓存，空白表示不适用或未测。',r[1],'上一次验证返回后已经有 HT。当前草稿所对应的目标向量还要等本轮验证完成。用后者做预测会泄漏答案。采集以每个前缀 31 行 BF16 分块保存，合计每个位置 248 KiB，在线控制只需目标和当前 MTP 各一行。']
 out+=['## 表 3　额外信息与相同追加次数的结果','严格面板共 927 个前缀，其中 8K 有 411 个合法停止、98 次机会，32K 有 420 个合法停止、108 次机会。到达上限的 96 个位置不能追加，仍计入后面的吞吐。等量净收益固定 M5 追加总数，按机会分数选位置，再用原推荐长度，单位为等价 token。',r[2],'在主表的 H0 至 H10 中，累计置信度 H1 的 AP 两档最高。它不读取隐藏向量，也没有使用 V3 的预测。这是值得保留的简洁对照，未预先登记为优胜者，仍需新题验证。仅看 32K，H5 在相同追加量下比 H2 多拿约 4.455 个等价 token。8K 却少拿约 10.051 个。32K 的 32 维版本机会 AP 较高，但它在同一操作点的净收益低于 16 维版本。改进整体排序不保证最值得执行的那一小批动作选得更好。']
 out+=['## 表 4　控制置信度后还有多少区分力','概率区间左闭右开，最后一档包含 1。以下按每个位置只算一次，使用三次预测均值。区间针对 H5 减 H2，稀少正例分箱仅供诊断。',r[3],'同题近邻中真正一正一负的配对只有 15 和 18 对。8K 排序命中由 10/15 降到 9/15，32K 由 11/18 升到 13/18。跨题和题内结果都不足以支持统一的隐藏向量规则。']
 out+=['## 表 5　能否把信号转成速度','单位为 tok/s。下面所有行都在新的同一面板复算。R7 使用联合表示决定 M5 推荐值是否值得执行。R8 和 R9 也负责长度。三者均按实测线性控制器的开关差计费，R8 和 R9 的费用是替代估计。R10 没有达到训练条件，表内保留缺项。',r[4],'比较基线按原面板预先冻结为 8K 的静态调度和 32K 的 noearly。新面板中，32K 原始 V3 比 noearly 还快约 0.011 tok/s，所以同时报告对实际最快冻结方案的余量。']
 out+=['## 表 6　每次还付得起多少成本','成本余量按候选总提交数除以基线吞吐，减去零新增模块时的总秒数，再除以全部实际调用次数。负值意味着把控制器做成免费也追不上该基线。',r[5]]
 return out
def interpretation():
 out=['## 研发判断与最小后续实验','**1–2　先问哪里浪费。** 两档漏掉机会的等价损失都大于选错长度。完美机会门控和原长度选择结合，相对 M5 的理想收益分别是 2.697% 和 2.386%。相对预先固定的强基线只剩 1.522% 和 1.892%。这是理想决策空间，不能直接当成可实现系统加速。','**3–5　目标向量和草稿向量能否互补。** 8K 单独加入草稿或目标的 AP 分别变化 −0.019、−0.045，两者同时加入变化 −0.041。32K 依次为 +0.013、+0.004、+0.024。32K 有弱互补迹象，但联合方案和基础组的 95% 区间跨过零，12 项主要预测比较均未通过校正。不能据此承诺可迁移的优势。','**6　相似前缀能区分吗。** 32K 在同题匹配中多排对 2 对，8K 少排对 1 对。控制深度后有判别力的配对很少。概率分箱方向反复变化，隐藏向量对基础预测残差的相关性接近零。','**7　长链在哪里。** 32K 延长 8 枚仍被接受的 AP 从 0.053 到 0.124，8K 从 0.043 到 0.032。两档分别只有 12 和 8 个正例。对实际允许的 +4，32K 联合方案从 0.210 降至 0.181。远期的少数好例子很难转化为本次 1、2、4 枚动作的收益。长链列不能确定一个普遍最好的表示。','**8–9　是否只是 token 或题型。** 对含上限的所有停止点，基础错误检测的 AP 是 0.811、0.754，加入两路表示后是 0.790、0.723。历史长度、简单 token 形态和重复模式均没有消除两档的方向差异。题型分布过于集中，无法排除题型捷径或词汇记忆。','**10–11　是否需要更大模型。** 32K 的 32 维联合表示 AP 为 0.394，8K 为 0.387。MLP 的 32K 表现随随机种子波动，8K 的原基础线性探针仍有竞争力。16 维足以做首轮筛查，没有证据能确定所需的最小维度。未触发 8、64、128 维扩展或共享联合预测头 T6。','**12–13　能否转成速度。** 先固定每个时钟的追加次数，再单独把错误时间和总时间限制在原 M5 的水平。表中不同列各自匹配一个预算。原始候选排序只使用折外分数。预算截点依赖事后账单，仅供诊断。']
 out.append(table('输入 特征 匹配次数 机会精度 等量净收益 等错误成本追回 等时间提交量',[[short(g),k]+vals(row('operating_points',g,method=k),'matched_n matched_prec matched_net matched_waste_gain at_time_N') for g in glist for k in ('H2','H5','H5_32')]))
 out.append('表 3 在三次时钟合并后作统一排序。这里先在每个保留时钟单独匹配，再平均。两种口径下方向一致。32K 按总时间对齐时，H5 相对 H2 只多交付约 4 个 token，8K 少交付约 11 个。此处只含可追加的位置。')
 for g in glist:
  r=row('table6',g,scope='both',policy='R7');v=delay(g,'R7')
  out.append('**'+short(g)+'**　R7 由零新增成本的 '+three(r['zero'])+' 降至 '+three(r['real'])+' tok/s。相对原 M5 为 '+three(v['vsM5'])+'%，相对预登记强基线为 '+three(v['vsStrong'])+'%。控制器成本即使完全消除，也达不到这档最快的冻结对照。')
 out+=['**14–15　下一代方法。** 建议暂缓把隐藏向量同时接入提前停止和追加。提前停止要先识别已经错误的候选，这次控制后的风险探针没有稳定优势。保留静态和 noearly 对照。如果以后继续，先用单个低成本预测器，只在原决策临界、还有合法追加长度时预测当前推荐动作的净收益。必须在训练折内确定触发阈值，将读回和预测费用计入，再评估有没有价值。这个条件调用方案本轮未实施。','**16　审稿人能认可的范围。** 已经支持的结论是特定模型、单请求、冻结前缀下的机会损失、可读取的表示、分折探测和实际调用成本。尚不能声称在线端到端提速，也不能推论其他模型、采样解码或完整 GDN 矩阵没有信息。按题独立样本少，题型单一，回放固定了前缀分布。预注册主检验之外的高分子组可能来自重复比较。','**后续最小验证规模。** 若仅验证 32K 的弱信号，建议先新增 32 道未见的 32K 题，覆盖至少两类任务，每题 16 个内部前缀，共 512 个。锁定 H1、H2 和 H5、原长度与同等调用预算，先看按题区间、实际效用和强基线。若要主张跨长度，再补相同规模的独立 8K 对照。该规模是控制成本的建议，未做功效保证。本轮没有启动这些任务。']
 return out
if __name__=='__main__':
 import shutil
 for f in ['REPRODUCE.md','protocol.json']:shutil.copyfile(S/f,O/f)
 blocks=summary()+interpretation()+support()+systems()+evidence()+['## 十张图与英文图注']+chartset()+['## 文件与复核','[复算说明](REPRODUCE.md) · [协议](protocol.json) · [运行证据](execution.json) · [逐位置采集索引](capture.csv) · [扰动检查](guard.csv) · [按题折划分](folds.csv) · [成本明细](cost_stats.csv) · [主检验](hypotheses.csv) · [策略检验](speed_tests.csv)。','六张主表以 table1.csv 至 table6.csv 保存。预测指标、操作点和时钟轮换见 metrics.csv、operating_points.csv、actions.csv.gz。向量和训练输入放在独立数据包中。[表 1](table1.csv) · [表 2](table2.csv) · [表 3](table3.csv) · [表 4](table4.csv) · [表 5](table5.csv) · [表 6](table6.csv)。底表保留复算精度。']
 (O/'REPORT.md').write_text('\n\n'.join(blocks)+'\n')
