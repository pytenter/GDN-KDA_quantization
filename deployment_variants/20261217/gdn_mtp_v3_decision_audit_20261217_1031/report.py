"""Render tables only from released aggregates."""
from pathlib import Path
import sys,csv,json,math,statistics,datetime
R=Path(sys.argv[1]);rows=lambda n:list(csv.DictReader((R/(n+'.csv')).open()))if(R/(n+'.csv')).exists()else []
def get(n,**kw):return [r for r in rows(n) if all(r.get(k)==str(v) for k,v in kw.items())]
def num(x):
 if x is None or x=='':return '—'
 if isinstance(x,int) or str(x).isdigit():return str(x)
 try:return f'{float(x):.3f}'
 except ValueError:return str(x)
def interval(x):return f"{float(x['change']):+.3f}% [{float(x['lo']):+.3f}, {float(x['hi']):+.3f}]"
def decision(x):return '证据不足' if float(x['lo'])<=0<=float(x['hi']) else ('A 较快' if float(x['lo'])>0 else '对照较快')
names=dict(lean='A',v3='C',match='S-match',fast='S-fast',dev='Fixed-dev',noadd='A-noadd',linear='A-C5',c4='C4-S3',c4no='C4-S10',linno='C5-S10',risk='R-now')
names.update(dict(zip(['svip-tuned','svip-plus','svip-min2','svip-min3'],['S','S+1','S-min2','S-min3'])))
L=lambda k:names.get(k,k)
G=lambda g:'32K' if g=='speed32' else '8K'
doc=[];p=doc.append
def table(title,columns,body):
 data=list(body)
 if not data:return
 p(title+'\n');p('| '+' | '.join(columns.split())+' |');p('|'+'---|'*len(columns.split()))
 for t in data:
  assert len(t)==len(columns.split()),(columns,t)
  p('| '+' | '.join(num(x) for x in t)+' |')
 p('')
def both(n,**kw):return [x for x in get(n,**kw) if x['b'] in ['svip-tuned','svip-plus','svip-min2','svip-min3','fast','match','dev','v3']]
bands=[g for g in ['speed32','speed8']if get('natural',group=g)]
p('# Qwen3.5-9B 原生 MTP 决策诊断\n')
p('本报告限于 SPEED-Bench 已曝光高熵开发面板，每档 32 题。普通 RTX 4090，TP1、batch 1，FP32 GDN，原生 NEXTN 完整历史，greedy、无思考、自然 EOS，输出上限 4096。分支采样和完整自然请求分开计时。')
p('A 是 F1b + C9 + S3，C 是原 Utility-v3，S 是冻结阈值的 SVIP。S+1、最低猜两枚或三枚、成本与风险控制、训练折调优等均为自建消融。百分比为前者相对后者的变化，区间为按原题整簇重采样 10,000 次的 95% 百分位区间，跨零时证据不足。折外区间条件于已选规则。\n')
p('本次有效自然记录覆盖'+('、'.join(map(G,bands)) or '尚未完成')+'。\n')
if len(bands)==2:
 p('## 结论先读\n')
 p('**A 能把同样数量的草稿分到更有用的位置，但现有证据不足以把整套 A 定为优于 SVIP 停后补一枚的主算法。** 以下结论针对本次固定开发面板。对比 S+1，A 在 8K 和 32K 的同前缀主表均只相差不到 1%，两档的自然吞吐区间也全部跨零。8K 自然点估计较高，但按题只赢 15/32，32K 赢 13/32。两档按题速度比中位数都略小于 1。\n')
 p('**等预算下确有分配信号。** 相对事后调平草稿期望总量的 S，严格查表的 A 在 8K 快 2.758%，32K 快 2.080%。相对未调平的 S+1，查表差分别为 +3.212、+1.610 tok/s，执行路径的相对差分别为 −2.691、−2.458 tok/s。两者相加按未舍入值计算。相对 S+1 的在线收益因此大幅缩小。S-match 仍有平均深度差，只是近似控制。\n')
 p('**32K 的样本权重会改变答案。** 频繁提交更多 token 的长题会在总量中占更大比重。双方均结束的 21 题上 A 快 7.377%，但另 11 题贡献两组各自超过一半的输出，A 的点估计反而慢 6.114%。32K 后 2048 个位置的完整可达样本中，A 每轮平均猜 8.544 枚，S 猜 11.474 枚，分别接受 7.353 和 10.640 枚。比较同样走到此段的 6 题，A 慢 11.871%。只在原四个位置各取一轮不能反映这些长输出。各组分别采样，首处分叉和触顶都是结果变量，因此后半段证据不能用来认定某个内核或控制器造成质量变化。\n')
 p('完整性按物理和逻辑两种计数。自然生成 1536 个逻辑请求，实际 1488 个，8K 有 48 个重复规则按协议共用。两档所有同方法换卡输出哈希都相同。分支 1061 个实际起点，每个 35 路各两遍，共 74270 行。另 475 个计划位置因已自然结束而不可达，详见 [缺测清单](missing.csv)。按正式样本数计算的区间均以题为单位。\n')
 table('旧实验的核心结果能否从已经发布的逐行数据复算，表中旧档独立于本轮。','档位 口径 题数 旧A 旧S 变化与区间',([G(t['group']),'同前缀' if t['stage']=='fork' else '自然',t['prompts'],t['tps_A'],t['tps_B'],interval(t)]for t in rows('historical')))
 p('P0 已核对 1152 条旧高熵自然请求、64 条 AR、13266 条旧分支及 98 个部署文件。旧工程题的严格单段查表，8K 的 A、S、S+1 为 140.302、138.514、137.126 tok/s，32K 为 139.463、141.053、138.576 tok/s。这些数没有真实在线控制开销。旧版高熵数据没有完整 15 档查表，本轮重测了全部档位。\n')

p('## 表 1　完整自然生成\n')
table('自然生成是否真正提速，按首包之后的总交付除以总秒数统计。','输入 方法 请求 tok/s 每轮ms 每轮提交 平均k 浪费 判断 回读 TTFT秒 请求秒 长度 触顶',([G(t['group']),L(t['arm']),*[t[k]for k in 'requests tps ms commit k waste checks reads ttft seconds length cap'.split()]]for t in get('natural',device='both')))
for n,opts in [('natural_pairs',dict(device='both')),('prefix_pairs',dict(scope='primary'))]:
 if n=='prefix_pairs':p('## 表 2　三轨迹同前缀\n')
 table('比较 A 对各方法的同题收益，胜平负按题计。' if n=='natural_pairs' else '只看 8、64、256、1024 位置三种来源共同有效的原生轮，题内等权后再比较总量。','输入 对照 题数 A速度 对照速度 变化与区间 胜/平/负 结论',([G(t['group']),L(t['b']),t['prompts'],t['tps_A'],t['tps_B'],interval(t),'/'.join(t[k]for k in ['wins','ties','losses']),decision(t)]for t in both(n,a='lean',**opts)))
table('检查自然生成按题中位数、逐卡结果和去掉任意一题的敏感性，变化单位均为百分比。','输入 对照 题中位 卡0 卡1 去一题最低 去一题最高',([G(t['group']),L(t['b']),100*(float(t['median'])-1),*[get('natural_pairs',group=t['group'],device=d,a='lean',b=t['b'])[0]['change'] for d in (0,1)],100*(float(t['omit_min'])-1),100*(float(t['omit_max'])-1)]for t in both('natural_pairs',a='lean',device='both')))
table('各计划位置有多少题可同时从三种来源取样。','输入 计划位置 共同题数 来源起点',([G(t['group']),t['plan'],t['prompts'],t['starts']]for t in get('availability',source='all')))
table('验证集上调近平均深度后，实际差额还剩多少。','输入 范围 起点 A减S-match平均k 选深度一致率',([G(t['group']),t['scope'],t['starts'],t['k_gap'],t['agreement']]for t in get('prefix_pairs',a='lean',b='match')if t['scope']in('primary','extended')))
table('折外规则由另外 24 题选出，下表列出对应验证折的实际平均深度。','输入 验证折 策略 阈值或固定档 训练速度 训练k 验证k 验证A的k 搜索端点',([G(t['group']),t['fold'],L(t['rule']),t['threshold'] or t['arm'],t['tps'],t['k'],t['test_k'],t['test_A'],'是' if t['endpoint']=='True' else '否']for t in get('selection',selected='True')))
table('把计划位置扩展到后半段后，比较结论是否发生变化。','输入 对照 起点 题数 A速度 对照速度 变化与区间',([G(t['group']),L(t['b']),t['starts'],t['prompts'],t['tps_A'],t['tps_B'],interval(t)]for t in both('prefix_pairs',a='lean',scope='extended')if t['b']in ('svip-tuned','svip-plus','fast','match','dev')))
p('## 表 3　A 与 S 的动作差\n')
p('one 表示恰好多一枚，more 表示至少多两枚，one_two 是恰好多一枚中的子集。补齐只计最后一次动作在 m<14 时锁定 m+1。m=14 追加到上限单列，S3 与 S10 在此无法区分。\n')
table('在原四位置上，多猜是否真的增加了交付量。','输入 分类 起点 正比例 相同比例 负比例 Δ交付 Δ毫秒 Δ检查 补齐 达15',([G(t['group']),t['category'],*[t.get(k) for k in 'n positive same negative dN ms checks fill forced15'.split()]]for t in get('actions',scope='primary')))
table('A 在哪一枚判断后直接锁定下一枚，频率按原四位置共同起点计。','输入 第m枚后 补齐次数',([G(t['group']),t['k'],t['add_at_m']]for t in get('histogram',arm='lean',scope='primary')if int(t['add_at_m'])))
p('## 表 4　相同草稿预算和开销分解\n')
table('严格交集排除了哪些点，排除条件可能重叠。','输入 原始行 留存行 块 单点块 终止 非嵌套 输出不相容 接受不一致 固定档不符',([G(t['group']),*[t.get(k,0) or 0 for k in 'raw retained blocks single terminal nested compatible consistent_L selected_k'.split()]] for t in get('strict',mode='strict',scope='primary')))
table('固定单段查表下，比较 A 与平移 S、打乱 A 及真实控制器，差值为 tok/s。','输入 对照 A查表 对照查表 查表变化与区间 查表差 实现差 线上差',([G(t['group']),L(t['b']),t['tps_A'],t['tps_B'],interval(t),t['lookup_delta'],t['overhead'],t['live']] for t in get('budget_pairs',mode='strict',scope='primary')))
p('shiftS 通过分段线性插值在每个题、轨迹、重复块匹配 A 的期望总量。shuffleA 是打乱 A 的深度直方图后的精确期望。两者只用于事后解释。实现差包含分段、同步、控制和其他执行路径差异。\n')
table('在 C 来源的 64、1024 计划位置固定候选和深度，比较分段、同步和判断各自改变了多少墙钟时间。','输入 方法 差分 配对次数 毫秒 下界 上界',([G(t['group']),L(t['arm']),t['a']+'−'+t['b'],t['pairs'],t['delta_ms'],t['lo'],t['hi']]for t in rows('cost_pairs')if t['arm']in ('lean','svip-tuned','svip-plus')))
p('plain 执行单段，segment 只复放分段，empty 额外回读标量，device 在 GPU 计算判断但按预定动作执行，online 按真实判断推进。各差分存在重叠，不能相加。GPU 事件独立采集，见 cost.csv。\n')
if len(bands)==2:
 p('A 执行真实判断相对单段多花 8K 0.874、32K 0.743 ms/轮。S+1 在各自固定候选下只多花 0.137 和 0.140 ms/轮。A 从只分段到空读回的增量分别为 0.766 和 0.683 ms/轮，远大于单独分段的 0.018 和 0.006 ms/轮。这个控制实验支持优先降低等待成本，但各策略的 k 与分支面板不同，不能把这些差额直接加回自然速度。\n')
table('在更宽松的样本范围或排除单点块后，A 的预算分配效果如何变化。','输入 范围 筛选 比较 题数 A速度 对照速度 变化与区间',([G(t['group']),t['scope'],t['mode'],t['b'],t['prompts'],t['tps_A'],t['tps_B'],interval(t)]for t in get('budget_pairs',b='shiftS')))
p('严格交集上的误差项可重叠。原四位置两档均无单起点块。主要结论用每题等权的严格交集。每个重复先按题、来源分别匹配预算，边界 k=15 只取最高档。预算总量最大误差阈值为 1e−6。\n')
p('## 表 5　未来预测、成本与一步补齐\n')
table('在统一 F1b 下分别固定成本或停止规则，R-now 只看当前位置拒绝风险。','输入 前者 后者 前者速度 后者速度 变化与区间 深度一致率',([G(t['group']),L(t['a']),L(t['b']),t['tps_A'],t['tps_B'],interval(t),t['agreement']] for t in get('prefix_pairs',scope='primary') if t['b']in ('risk','noadd','linno','c4no','linear','c4')))
table('S3 相对 S10 的绝对增量是否随成本模型变化，用差中差比较。','输入 成本一 成本二 交互tok/s 下界 上界',([G(t['group']),L(t['a']),L(t['c']),t['delta'],t['lo'],t['hi']]for t in get('interaction',scope='primary')))
p('C4 与 C5 均在生存率前缀不增时表现为阈值。前者使用训练网格，后者由线性价格的边际成本给出，等号分别为保留与优先短档。C5 在旧折外预测上逐深度与边际规则的差异见 methods.json。\n')
p('## 表 6　长输出、触顶与重复\n')
table('按本轮第一枚新交付 token 的位置看前后段成本，分段使用逐轮时钟。','输入 方法 段 可达题 轮数 N 秒 tok/s k 有效接受 判断 触顶请求 四元重复 邻接重复',([G(t['group']),L(t['arm']),['1–256','257–1024','1025–2048','2049–4096'][int(t['period'])-1],*[t[k]for k in 'prompts rounds N T tps k accepted checks cap dup4 adj'.split()]]for t in sorted(get('segment_summary',anchor='start'),key=lambda r:(r['group'],r['period'],r['arm'])) if t['arm']in ('lean','svip-tuned')))
table('按 A/S 终止情况及原 AR 独立分层后，吞吐和交付权重如何变化。','输入 分组 题数 A速度 S速度 变化与区间 A权重 S权重',([G(t['group']),t['scope'],t['prompts'],t.get('tps_A'),t.get('tps_B'),interval(t) if t['ratio']else None,t.get('A_tokens'),t.get('S_tokens')]for t in rows('termination')))
p('触顶和重复是结果变量，不能据此筛掉主表样本或评价回答质量。邻接重复统计被长度 4–32 的相邻相同片段覆盖的 token 比例。按轮末归段的敏感性与计时残差分别见 segment_summary.csv 和 requests.csv。\n')
table('仅保留双方都走到该段的题，比较 A/S 的分段速度及不确定性。','输入 段 共同题数 A速度 S速度 变化与区间',([G(t['group']),t['period'],t['prompts'],t['tps_A'],t['tps_B'],interval(t)] for t in get('segment_pairs',anchor='start')))
table('自然速度的绝对差可分解为题内速度项与两方法花在各题上的时间占比项，单位 tok/s。','输入 题内速度 时间占比 总差',([G(t['group']),t['within'],t['time_share'],t['total']] for t in get('decomposition',key='total')))
p('题内速度项按两方法平均时间占比加权，时间占比项按两方法的题内平均速度加权。此恒等式是描述性分解，双方生成的文本未固定。\n')
table('使用所有可达样本，按每段交付量除以该方法完整解码时间，差分相加回到自然吞吐差。','输入 输出段 A题数 S题数 A输出权重 S输出权重 净差tok/s',([G(t['group']),*[t[k] for k in 'period n_A n_S A_share S_share net'.split()]]for t in get('segment_mix',anchor='start')))
p('32K 前两个输出段的净贡献合计 +0.830 tok/s，后两个段合计 −0.705 tok/s。它们的和与原始精度的 +0.126 tok/s 一致。不同于同题配对，这个恒等式包含所有已交付 token，无法给未生成的文本计算反事实成本。\n')
p('## 表 7　正确性与分叉\n')
table('各阶段通过收据核查的工作量以及峰值显存是多少。','任务 请求 起点 峰值MiB 动作比较 固定档 回滚',([t['job'],*[t.get(k) for k in 'requests starts peak eager native rollback'.split()]]for t in rows('audit')))
table('对两次换卡生成分别定位 A 和 S 的第一个不同输出 token，位置从 1 起计。','输入 重复 题数 分叉题 首处分叉中位数 前256内 前1024内 同轮起点 宽度不同 分叉前重复A 分叉前重复S',([G(t['group']),*[t[c]for c in 'rep keys changed median by256 by1024 same_start different_width A_previous_repeat S_previous_repeat'.split()]]for t in rows('first_split')))
p('分叉前重复只使用此前已输出的片段。不同验证宽度和先前提交形状都可能影响数值，不能仅凭首次分叉发生在重复之前就作因果判断。\n')
for g in bands:
 x=get('divergence',group=g);s=rows(g+'_state_diagnostics');v=rows(g+'_width')
 p(f"{G(g)} 有 {sum(int(q['equal'])for q in x)}/{len(x)} 对输出完全相同。分叉复核覆盖 {len(s)} 题，同宽重复 {sum(q['same_logits']=='1' and q['twin']=='1' for q in v)} 次 logits 哈希相同，改变宽度后在分叉位置观察到 {sum(int(q['at_div'])for q in v if q['twin']=='0')} 次 top-1 变化。宽度变化不能自动解释前序状态差异。未完成独立历史分段干预的个案保留 unresolved。\n")
for g in bands:
 sv=rows(g+'_state_diagnostics')
 if not sv:continue
 def rel(v):return 100*float(v) if v else None
 table(G(g)+' 固定哈希抽查。只在文本、逻辑位置可比时计算相对 L2 百分比，分母为 A。KV 比较最近 128 个位置，GDN 汇总卷积、检查点和有效环槽。','题号 分叉位 A已交付 S已交付 A前轮 S前轮 同候选 A间距 S间距 logits最大差 目标KV% 草稿KV% GDN%',([t['key'],*[t.get(k) for k in 'div A_gen S_gen prior_A_rounds prior_S_rounds same_complete_chain A_margin S_margin delta_logit'.split()],*[rel(t.get(c))for c in ['last128_target','last128_draft','logical_state_relL2']]]for t in sv))
 p('同位置、同宽、候选一致的样本 '+str(sum(q['same_start']=='True' and q['same_complete_chain']=='True' and q['A_k']==q['S_k'] for q in sv))+' 题。各臂的固定候选回放重复、仅改宽度的排名和 logit 差分别见 '+g+'_width.csv、'+g+'_logits.csv。历史分段来自实际线上轨迹，未用人工固定分段进行独立因果干预。\n')
if len(bands)==2:
 p('32K 样本 11、18、23 在相同已消费文本、同一验证宽度和同一候选下仍出现分叉。目标和草稿缓存的相对误差均非零。在 18 号中历史提交长度完全相同，但此前用过的验证宽度不相同。不能把所有差异都归给当步验证宽度、某个历史分段或某次状态写回。\n')
 p('首轮回滚短测的两条进程在读取 old.json 时退出，均未生成样本。修复只给启动器补上面板目录，保留同一冻结输入、控制器和推理代码。已验证的资格块未重跑，失败记录见 [failures.csv](failures.csv)。\n')
p('## 表 8　组件判断\n')
table('正值支持前者，负值支持后者，未分辨时保留对照。','输入 组件 前者 对照 变化与区间 证据',([G(t['group']),label,L(t['a']),L(t['b']),interval(t),('证据不足' if float(t['lo'])<=0<=float(t['hi'])else '支持前者' if float(t['lo'])>0 else '支持后者')]for a,b,label in [('c4no','risk','未来预测'),('lean','linear','非线性成本'),('lean','c4','原成本与阈值'),('lean','noadd','一步补齐'),('lean','svip-plus','统一补一枚')] for t in get('prefix_pairs',scope='primary',a=a,b=b)))
table('自然生成中的组件差值单独列出，避免把单轮收益套到整题。','输入 对照 A速度 对照速度 变化与区间 判读',([G(t['group']),L(t['b']),t['tps_A'],t['tps_B'],interval(t),decision(t)]for t in get('natural_pairs',device='both',a='lean') if t['b'] in ('c4','linear','noadd')))
p('原位线上复算与其他明细见 [复算说明](REPRODUCE.md)、[同题明细](prompt_pairs.csv)、[位置覆盖](coverage.csv)、[预算块](budget_blocks.csv)、[换卡核对](swap_summary.csv)、[硬件成本诊断](cost_pairs.csv) 和 [资源账本](resource.csv)。每档每种方法的 64 次逻辑自然请求属于相同 32 道开发题的两个重复。\n')
if len(bands)==2:
 p('### 下一批建议\n')
 p('1. 保留 A 做完整对照，S+1 作为必须击败的简单规则，同时保留 S、S-min2 和折外阈值。两档 S+1 在共同起点和自然生成都没有被稳定击败，不能以只对 S 的提升立论。')
 p('2. 优先保留 S3 的一步补齐。相同 C9 下两档同前缀区间均为正。到自然生成时两档方向相反且区间跨零，所以只能主张采样轮收益。')
 p('3. 让训练侧线性成本 C5 与原 C9 同时进入下一批。C5 的自然吞吐点估计在两档都高于 C9，但不确定性大。C4 与 C5 的主要区别是阈值来源及平局，简化路线优先选 C5，保留 C9 作对照。')
 p('4. 保留 R-now 与 C4-S10 作预测价值检查。未来预测在 8K 同前缀仅有小幅正收益，32K 方向相反且区间跨零。这两个控制器本轮没有整段自然实验，不能宣称未来预测不可替代。')
 p('5. 后续优先压低控制过程的标量等待成本。固定 k 的对照只能定位执行差异，无法把交互完全归给某一次读回。下一批若按计划开展，再加入正式论文对照和独立确认。本轮未启用留出题。\n')

p('以上结论只适用于已经曝光的开发面板。分支结果反映被采样起点的一轮表现，完整自然吞吐还受不同文本、后续轮次和时长权重影响。不得外推到独立留出、回答质量或其他设备。\n')
(R/'REPORT.md').write_text('\n'.join(doc)+'\n')
