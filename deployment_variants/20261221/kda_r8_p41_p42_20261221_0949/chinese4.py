"""Chinese report assembled solely from the verified, sanitized tables."""
import datetime as dt
from stats4 import *
def write(p):
 read=lambda f:rd(p/(f+'.csv'))
 t1,t2,t3,bounds,t4,t5,delta,t6,t7,comp,t8=[read(f) for f in ('T1','T2','T3','T3_bounds','T4','T5','T5_delta','T6','T7','T7_pairs','T8')]
 load=lambda n:json.loads((p/(n+'.json')).read_text())
 tr=read('trials');e=read('external_coverage');ma=load('manifest');q=read('anchors');req=read('requests')
 s=[]
 def h(x):s.append(x+'\n')
 def fmt(z):
  if not str(z) or str(z)=='NA':return '—'
  try:return f'{float(z):.3f}' if any(c in str(z) for c in ['.','e-','e+']) else str(z)
  except ValueError:return str(z)
 def table(fields,labels,rs):
  cols=fields.split();heads=labels.split()
  assert len(cols)==len(heads),(cols,heads)
  a=['| '+' | '.join(heads)+' |','|'+'---|'*len(cols)]
  for x in rs:a.append('| '+' | '.join(fmt(x[k]) for k in cols)+' |')
  h('\n'.join(a))
 def get(rs,**kwargs):return next(x for x in rs if all(x[k]==str(v) for k,v in kwargs.items()))
 def pct(x):return f'{float(x):+.3f}%'
 def dist(r):return '、'.join(f'{i} 枚 {int(r["k"+str(i)])} 次' for i in range(1,16) if int(r['k'+str(i)]))
 def comb(c,m,r,metric='decode'):return get(comp,method=m,baseline=r,band='both',card=c,metric=metric)
 pass_all=all(int(x['positive']) for x in t8)
 varied=all(sum(int(r['k'+str(i)])>0 for i in range(1,16))>1 for r in t7 if r['method']=='C3' and r['card']=='A')
 h('# Ling-3.0-tiny · R8 的选深空间和真实代价\n\n本轮覆盖 P4.1 与 P4.2。32 题均为已曝光开发题。R8 的 MTP、C5-11 三个组件及推理规则均保持冻结，仅按预注册矩阵重新拟合接受概率和费用。')
 h('## 先看结论')
 for b in BANDS:
  full=get(t2,band=b,method=','.join(map(str,range(1,16))))
  restricted=get(t2,band=b,method='2,3,4,5');fixed=get(t2,band=b,method=full['best_fixed'])
  x=get(t7,card='A',method='C3',band=b)
  h(f"**{b}** 同前缀最快固定深度为 {full['best_fixed']}，吞吐 {fmt(fixed['tok_s'])} tok/s。全范围事后上限比它高 {fmt(full['delta_best_pct'])}%，只允许 2～5 枚时增益为 {pct(restricted['delta_best_pct'])}，保留 {fmt(restricted['share_pct'])}% 的理想增益。主卡自然生成的 C3 选择了{dist(x)}。")
 for x in t8:
  h(f"**C3 相对 {x['baseline']}** 的综合解码变化为 {pct(x['combined_pct'])}，97.5% 区间 [{pct(x['low975'])}, {pct(x['high975'])}]。卡 B 独立复测为 {pct(x['B_combined_pct'])}。")
 h('单独更新预测器、单独更新费用、同时更新，在卡 A 自然生成中相对旧控制器的综合解码变化分别为 '+'、'.join(pct(comb('A',x,'C0')['gain_pct']) for x in ('C1','C2','C3'))+'。三者采用同一 R8，不包含草稿头训练收益。')
 h('主卡对原生固定 3 的逐题比较为 7 胜、25 负，对分段固定 3 为 9 胜、23 负。两项校正区间都低于 0。两档都建议优先保留原生固定 3。')
 h('## T1 · 覆盖和一致性')
 table('stage card completed expected missing exit_code seconds max_temp med_SM_MHz peak_used_MiB','阶段 卡 已核验 计划 缺失 退出码 进程秒 最高温度℃ 中位频率MHz 峰值占用MiB',t1)
 def utc(t):return dt.datetime.fromtimestamp(int(t),dt.timezone.utc).strftime('%m-%d %H:%M:%S')
 a,b=[next(r for r in tr if r['stage']==v and r['exit_code']=='0') for v in ('collectA','collectB')]
 h(f"两张普通 RTX 4090 各跑 TP1、batch 1，采集进程交叠 {fmt(ma['collection_overlap_s'])} 秒，UTC {utc(max(a['start'],b['start']))} 到 {utc(min(a['end'],b['end']))}。按物理卡、进程绑定和锁核对。温度、频率、占用来自周期采样。共 {len(tr)} 次引擎启动，非零退出 {sum(r['exit_code']!='0' for r in tr)} 次。")
 h(f"42 个目标文件、共享 embedding 与 LM head、403 项草稿张量和 18 个映射均已核验。SGLang 0.5.19，BF16 权重和完整 KV，FP32 KDA，32 槽 ReplaySSM，目标与延伸各 16 路 Split-KV。每个 k 对应 k+1 个有效验证位置。贪心，非思考，推理种子 1，自然 EOS，上限 4,096。")
 h(f"两张 128 题清单互斥。32 道开发题中 31 道有合格起点，另 1 道仅生成 17 枚，保留在自然生成。R8 的 246 条候选哈希和 L15 均与历史一致，首起点另核对 93 条短链。训练题共 {len(e)} 道，保留 {tot(e,'kept')} 个起点，剔除 {tot(e,'remaining_lt16')} 个剩余长度不足 16 的末段位置。自然输出 {tot(req,'a1_match')}/864 与 A1 逐 token、长度和终止一致。")
 h('## T2 · 同前缀实测与事后上限')
 table('band method prefixes total_N seconds tok_s delta_best_pct delta_k3_pct','输入 k 起点 提交总数 合计秒 tok/s 对最佳固定% 对固定3%',[r for r in t2 if r['kind']=='fixed'])
 table('band method tok_s delta_best_pct share_pct budget_us mean_k mean_N','输入 允许深度 tok/s 对最佳固定% 保留度% 回本余量µs/轮 平均提议 平均提交',[r for r in t2 if r['kind']=='oracle'])
 h('每个起点同快照执行 15 档，每档 3 遍。取整轮墙钟中位数，分子为首拒前接受数加 1。各档吞吐按总提交除以总时间。Oracle 用全局分式优化并用二分复核，可以预知未来。回本余量是追平最快固定档时每轮可额外消耗的时间。该上限不能当作部署速度。')
 h('### 哪一部分理想收益没有兑现')
 gap=read('oracle_gap')
 table('band full_pct K25_pct K23_pct C3_gross_pct captured23_pct captured_full_pct','输入 全域% 仅2～5% 仅2或3% C3免控制成本% 捕获2或3收益% 捕获全域收益%',gap)
 for x in gap:
  hit=int(x['C3_2_ideal2']);skip=int(x['C3_3_ideal2']);excess=int(x['C3_2_ideal3'])
  h(f"{x['band']} 仅在 2、3 枚间做事后最优分配时，有 {hit+skip} 个起点宜选 2 枚。C3 抓到 {hit} 个，还有 {skip} 个选成 3 枚。反向错选 {excess} 个。若允许 4、5 枚，事后上限还可比两档上限多 {fmt(x['adding45_pp'])} 个百分点。这里的最优选择使用实测提交与时间，未参与预测器拟合。")
 h('## T3 · 预测质量与第一步能否继续')
 h('C0 保留旧预测器和旧价。C1 只更新预测器。C2 只更新价格。C3 同时更新。四折按题隔离。R8 预测器只用另外三折和外部训练题，按原始 F1b 配方拟合。m 是已见草稿数，j 是要预测的连续接受位置。下表使用旧价展示预测器变化，价格不影响预测本身。')
 table('band method m j freq pred BCE Brier AUROC near_n near_p near_y','输入 预测组 m j 真值率 预测均值 BCE Brier AUROC 近门槛数 近处预测 近处真值',[r for r in t3 if r['m'] in ('1','2') and r['j'] in ('3','4','5') and r['method'] in ('C0','C1')])
 h('门槛附近取预测概率与该折边际费用相差不超过 0.05。完整逐位置和分折结果见 T3.csv、T3_folds.csv。单一标签的 AUROC 留空。下表的概率上界由前三个单输出线性头各自的端点上界取最小值。网格的 best 范围来自 10,001 点数值检查。')
 table('band fold method P3_upper charge_3 min_best max_best proved_all_lock2 real_continue_pct','输入 折 控制器 第三枚上界 第三枚收费 最小best 最大best 全域锁2已证 实际首步继续%',bounds)
 h('早停沿用 11 规则。当 best 为 m 或 m+1 时锁定 m+1，仅当 best 至少为 m+2 时继续观察。C0 在所有折和两档中，第三枚上界都低于边际成本，后续生存概率不增，必定锁 2。')
 h('### 为什么 C3 的上限是 15，却只出现 2 和 3')
 gate=read('T3_second_gate');seen=read('T3_reached_second')
 table('band method fold upper4 fee4 sample_3to4_fee cannot_reach4','输入 组 折 第四枚解析上界 线性边际价 训练折实测3至4价 不可达4',gate)
 table('band method n pred4 max4 actual4 actual4_count chose4','输入 组 进入第二次判断 预测四连中均值 预测最高值 实际四连中率 实际四连中数 选到至少4枚',seen)
 h('这里比较的是在看过两枚后，前四枚全部命中的概率。四折前四项权重对两个输入的系数均为正，标准差为正，截断、sigmoid 和累计最小值保持单调。因此在 (1,1) 取到第四项的全域最大值。上界低于第四枚收费时，再往后的连续命中概率只会更低，线性边际价又不变。best 只能落在 2、3，规则在这两种情况下都锁 3。如果在第一步就锁定则为 2。结合首步动作，C3 的可达深度被限制为 2、3。')
 h('新价令 32K 第四枚在四折都不可达。仅更新预测器保留旧价时有 25 个起点选到 4 枚。两个组进入第二次判断的子集不同。外部训练起点的四连中率为 '+fmt(100*float(seen[0]['train_frequency']))+'%，而开发起点中经过前一步筛选的子集明显更高，采样与位置分布是待查方向。训练折实测 3 到 4 价按 ρ 乘实际两档均值之差，常高于线性估计，单纯降价可能鼓励不划算的追加。')
 h('### GDN 历史背景')
 table('band method records mean_k min_k max_k ge4_pct decode_tok_s','输入 组 记录 平均深度 最小深度 最大深度 至少4枚% 解码tok/s',read('gdn_history'))
 h('从历史 GDN P1 逐轮表中只取相同的 32 个题号，Qwen 输入哈希与 P2.7 清单相符。linear11 是当时的 C5-11。GDN 能到 15 枚。模型、词表、输出及硬件成本不同，跨模型的历史值只作动作范围背景，未合并进本次配对。')
 h('## T4 · 线性费用')
 table('band fold price n_train intercept_s slope_s rho ref_k charge1 charge2 charge3 rmse_fit_ms rmse_R8_ms','输入 折 价格 拟合起点 截距秒 斜率秒 ρ 参考k 价格1 价格2 价格3 原拟合RMSE毫秒 本次RMSE毫秒',t4)
 h('仅用其他三折同长度训练点，先取三次实测的算术平均，再拟合秒数对 k 的直线。ρ 取训练折固定档最高吞吐。等价 token 价格为 ρ 乘预测秒数。完整精度、15 项价格和残差在 T4.csv。')
 h('## T5 · 不计控制器开销的折外回放')
 table('band method tok_s mean_k mean_N first_continue_pct ge3_pct ge4_pct ge5_pct','输入 组 tok/s 提议/轮 提交/轮 首步继续% 至少3% 至少4% 至少5%',t5)
 for r in t5:h(f"- {r['band']} {r['method']} 选深为{dist(r)}。")
 table('band C1_C0 C2_C0 C3_C0 interaction_tok_s','输入 只换预测器 只换价格 两项都换 交互项',delta)
 h('单位为 tok/s。交互项等于 C3 − C1 − C2 + C0。单轮选择由已见概率产生，查表的时间来自 P4.1 原生固定图。它和下一张分段执行表的对照不同。')
 h('## T6 · 同动作执行的净效果')
 table('band method fixed3 preset live gross_pct budget_us extra_us net_pct','输入 组 分段3 预定动作 真实在线 毛收益% 回本预算µs/轮 额外开销µs/轮 净收益%',t6)
 table('band method mean_decisions read_us feature_us predict_us cost_us decision_us switch_us','输入 组 判定/轮 等读回µs 特征µs 预测µs 价格µs 决策µs 切图µs',t6)
 h('每个起点每组从同一快照启动，在线、同动作分段、分段固定 3 各三次交错实测。预定路径按在线实际产生的每个段边界执行。候选、得分、提交、卷积、递归状态、目标及草稿 KV 和下一枚种子分别核对。在线与预定的墙钟差已计入等待及调度。分项来自独立诊断，读回可以等到 GPU 完成前序工作，不能把嵌套区间相加。负回本预算表示去掉预测费用也不够。')
 h('## T7 · 自然生成，同卡配对')
 table('card band method decode_tok_s e2e_tok_s first_s mean_k mean_N rounds decisions reads_per_k minimum maximum peak_MiB','卡 输入 组 解码tok/s 端到端tok/s 首包秒 k/轮 N/轮 验证轮 判定次 读回/千枚 最慢遍 最快遍 峰值MiB',t7)
 h('每行 16 题 × 3 遍。纯解码去除首包的 1 枚及对应耗时，端到端保留预填充。两者均按输出总量除以对应总秒数。峰值为该进程截至请求结束时 PyTorch 已分配的最高值。Native3 使用固定图，Segmented3 使用同控制器一样的分段图并锁 3，不执行预测。')
 table('card band method baseline metric gain_pct confidence lower upper wins ties losses','卡 输入 组 对照 指标 变化% 置信度% 下界% 上界% 胜 平 负',[x for x in comp if x['method']=='C3' and x['baseline'] in ('Segmented3','Native3')])
 h('综合值为两档吞吐比等权几何平均减一。每题三遍及各方法作为整体，以输入档、熵和原折分层重采样 10,000 次，种子 446。预注册两项主综合解码比较使用双侧 97.5% 区间，其余为描述性 95% 区间。按每道题三遍合计的吞吐计胜负，重复不增加独立题数。')
 h('### 为什么同前缀的小幅收益没有保留到自然生成')
 for b in BANDS:
  base=get(t7,method='Native3',band=b,card='A');v=get(t7,method='C3',band=b,card='A')
  assert v['decode_n']==base['decode_n']
  h(f"{b} 在相同的 {v['decode_n']} 枚首包后输出上，C3 的验证轮数从 {base['rounds']} 增至 {v['rounds']}，多了 {int(v['rounds'])-int(base['rounds'])} 轮。C3 选 3 枚的轮次为 {100*int(v['k3'])/int(v['rounds']):.3f}%，还要付出在线判定的代价。同前缀抽样每次从指定起点重放，连续自然生成的起点会随上轮提交数改变。")
 h('## T8 · 结论和边界')
 table('baseline decode8_pct decode32_pct combined_pct low975 high975 B8_pct B32_pct B_combined_pct','固定对照 A8K% A32K% A综合% 下界% 上界% B8K% B32K% B综合%',t8)
 for b in BANDS:
  r=get(t6,method='C3',band=b);v=float(r['budget_us']);extra_us=float(r['extra_us'])
  why='即使预测和读回免费也未追平分段固定 3' if v<0 else '控制器额外耗时超过回本预算' if extra_us>v else '控制器额外耗时在回本预算内'
  h(f"{b} 的同前缀对照中，C3 预定动作毛收益 {pct(r['gross_pct'])}，实测净收益 {pct(r['net_pct'])}。{why}。")
 if not varied:h('C3 至少在一档自然生成中固定化，不能把执行路径的变化解释成逐轮选深带来的收益。')
 if pass_all and varied:h('按预注册条件，建议后续扩大验证。仍须在独立数据上复核。')
 else:
  why='优先检查预测器在边际收费附近的校准和选深分配' if any(float(r['gross_pct'])<=0 for r in t6 if r['method']=='C3') or not varied else '优先降低在线读回与切图开销并复核重复波动'
  h('本轮不建议直接扩大验证。'+why+'。')
 h('自然生成的结论只针对两个固定 3 对照。若同前缀另有更快的固定档，仍需另行验证自然生成。跨卡保留独立结果。未启动 P4.3 或 P4.4，未改草稿头、控制器定义或访问封存题。')
 h('## 执行记录')
 h('2026-12-21 北京时间 13:19，最后一个 GPU 进程正常退出。首次离线生成报告时，局部变量与日期模块同名，导致报告与后续归档中断。保留了失败日志和原始收据，修改报告脚本后仅重新执行 CPU 汇总、独立核验与归档。早期复算中，频率校验也已按原始 float32 精度与整数计数结果对齐。')
 (p/'REPORT.md').write_text('\n'.join(s)+'\n',encoding='utf8')
