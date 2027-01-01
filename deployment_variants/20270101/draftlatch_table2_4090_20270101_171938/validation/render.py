import math,csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'received'/'DL1536_Results'
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
main=read(src/'table2.csv')
det=read(src/'by_workload.csv')
sens=read(src/'sensitivity.csv')
cells=read(src/'by_gpu.csv')
old=read(here.parent/'historical_table.csv')
def fmt(x):return f'{float(x):+.3f}'
def ci(r):return '['+fmt(r['lo95'])+', '+fmt(r['hi95'])+']'
def at(r):return fmt(r['decode'])+' '+ci(r)
keys=['output','time','calls','decode','e2e']
def ms(r):return [fmt(r[k]) for k in keys]
tname={'MT':'MT-Bench','GSM':'GSM8K','8K':'SPEED 8K','RB':'RoleBench','AH':'Arena-Hard CW'}
pairs=['Step / S5','DL / Step','DL / S5']
models=['9B','4B']
gm=lambda c:100*(math.sqrt(math.prod(1+float(q['decode'])/100 for q in main if q['contrast']==c))-1)
def md(head,data):
 return '\n'.join(['| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)]+['| '+' | '.join(cells)+' |' for cells in data])
out=['# DraftLatch 组件消融 · Table 2 复核稿',
'**DAP 贡献了主要提速，OLS 对 4B 的帮助更大。** 五项任务等权后，Stepwise 相对 Static-5 在 9B、4B 上分别提速 13.502% 和 13.203%。DraftLatch 相对 Stepwise 再提速 0.454% 和 2.068%。若再对两个模型取等权几何平均，三项对照的解码变化分别为 '+ '、'.join(fmt(gm(c))+'%' for c in pairs)+'。跨模型数字仅供描述。',
'## Table 2 · 五项任务等权变化',
'以下相对变化和区间均以 % 表示。交付为每轮解码 token，轮时为每个有交付轮的平均解码时间，调用按每千枚解码 token 统计。正值表示增加。解码吞吐及端到端吞吐越大越好。端到端包含预填充。',
md(['模型','对比','交付/轮','轮时','调用/千枚','解码','95% 区间','端到端'],[[r['model'],r['contrast'],*ms(r)[:4],ci(r),ms(r)[4]] for r in main]),
'S5 是 Static-5，每轮照常预测和读回四次，固定提五枚。Stepwise 观察 m 枚后使用第 m+1 列，严格高于 0.40 才继续。DraftLatch 使用第 m+2 列，提前锁定并补齐，达到上限时按协议直接验证。两者共用历史特征和冻结预测头。Step / S5 反映动态选深的整体效果。DL / Step 同时改变预测目标、最短深度、停止动作及同步次数，不能全归因于省下一次读回。',
'## 分任务对照',
md(['模型','任务','Step / S5 解码 [95%]','DL / Step 解码 [95%]','DL / S5 解码 [95%]','DL / Step 端到端'],[[m,n]+[at(r) for r in det if r['model']==m and r['dataset']==d]+[fmt(next(r['e2e'] for r in det if r['model']==m and r['dataset']==d and r['contrast']==pairs[1]))] for m in models for d,n in tname.items()]),
'## 为什么同样减少判断，净收益不同',
md(['模型','任务','DL / Step 交付/轮','轮时','调用/千枚','解码'],[[r['model'],tname[r['dataset']],*ms(r)[:4]] for r in det if r['contrast']==pairs[1]]),
'吞吐倍率等于交付倍率除以轮时倍率。9B 的 RoleBench 每轮多交付 6.597%，轮时增加 5.337%，净提速 1.196%。创意写作多交付 5.110%，轮时增加 4.919%，净变化只有 +0.182%，区间跨零。9B 的 8K 轮时增幅略大于交付增幅，点估计 −0.175%，区间也跨零。4B 在 RoleBench 和创意写作的轮时分别增加 3.715%、3.398%，保留了 +3.172% 和 +2.119% 的净收益。4B 五项的逐项区间均高于零，9B 只有 GSM8K、RoleBench 两项区间高于零。未经多重比较校正。',
'## 本次新增实测的绝对吞吐',
'单元格为纯解码 / 端到端 tok/s。只列本轮普通 RTX 4090 数据，历史分卡绝对值见原包 by_gpu.csv。',
md(['模型','任务','Aligned AR','Static-5','Stepwise','DraftLatch'],[[m,tname[d]]+[f"{float(r['decode_tps']):.3f} / {float(r['e2e_tps']):.3f}" for r in cells if r['model']==m and r['dataset']==d] for m in models for d in ['RB','AH','8K']]),
'## 旧表与新表',
'旧表按 DL20556 已归档的四基准口径复算，MT、GSM、HumanEval 各占 1/4，SPEED 的开发集 8K 和 32K 各占 1/8。新表使用 MT、GSM、正式 8K、RoleBench、创意写作各 1/5。下表变化用百分点表示。两表包含不同的任务、题目和设备，不能将差额当成换卡、改算法或软件优化的因果效应。',
md(['模型','对比','旧解码','新解码','差值 pp','旧端到端','新端到端','旧调用','新调用'],[[r['model'],r['contrast'],fmt(p['decode']),fmt(r['decode']),fmt(float(r['decode'])-float(p['decode'])),fmt(p['e2e']),fmt(r['e2e']),fmt(p['calls']),fmt(r['calls'])] for p,r in zip(old,main,strict=True) if (r['model'],r['contrast'])==(p['model'],p['contrast'])]),
'## 配对与敏感性',
'已核实原归档 requests.csv 的来源摘要和所复用 2,048 条记录的全部选用字段。每个模型使用 MT 64 场双轮对话、GSM 128 题的历史 RTX 4090 D 记录，另在普通 RTX 4090 上实测 80 道 RoleBench、80 道 Arena-Hard v2.0 Creative Writing、32 道 SPEED-Bench 8K 高熵 open_books。每项在同卡以内按总交付量与总秒数计算比值，先跨卡，再跨五项取等权几何平均。解码扣首包，端到端包含首包。只合并相对量。每题每法一次。',
'按任务、设备和题目分层，MT 类别、RoleBench 角色和 8K 长度四分位保留。MT 两轮绑定为同一抽样单位。配对 bootstrap 50,000 次，逐项 95% 百分位区间只反映题目抽样。两条模板渲染相同的 RoleBench 记录都保留，补充分析将两条合为一个抽样簇。以下均为 DL / Step。',
md(['模型','RoleBench 79 簇','合簇后五项','去掉 8K','新三项','旧两项'],[[m]+[at(next(r for r in sens if r['model']==m and r['contrast']==pairs[1] and r['dataset']==d)) for d in ['RB_cluster79','GM5_cluster79','without_8K','new3_4090','old2_4090D']] for m in models]),
'逐一去掉任一任务，9B 的 OLS 增益在 +0.270% 到 +0.612% 之间，4B 在 +1.794% 到 +2.303% 之间。合簇不改变点估计。任务和题目曾用于既往分析，本轮不能作为独立未见题泛化证据。',
'## 计数变化与验收',
'本批 384 条新 AR 对应 1,152 条投机输出，输入、完整 token 序列、长度与终止一致，逐轮轨迹通过独立检查。短题 1,280 条、8K 256 条，共 1,536 条。两模型各 768 条。另有 32 条资格检查，同一模型的投机组均捕获 27 张决策图，验证与延伸覆盖宽度 2–16。Static-5 全量满足调用数为轮数的四倍。正式解码使用 single104、τ=0.40、K=15、完整 LM Head、GDN FP32、BF16 完整 KV、ReplaySSM 32 槽、32 路 Split-KV、原生 NEXTN、CUDA Graph、TP1、batch 1、greedy、seed 1，非思考。短任务上限 1,024 枚，8K 上限 4,096 枚。',
'**跨批对照另计。** 320 条 RoleBench 和创意写作记录的长度、终止和计数均与旧 DL8 对照相同。64 条 8K 记录各至少有一个字段变化。原始输入封存摘要、32 条任务键、两个模型的 8K 输入指纹、控制器代码摘要和冻结头绑定已核对。下表统计字段可重叠。历史计数不含完整输出序列，无法定位跨批首个分叉或认定某种硬件为原因。不得将两批输出说成逐 token 一致。',
md(['8K 模型','任一差异','长度变','终止变','轮数变','调用数变','输出总量 旧→新','触顶 旧→新'],[['9B','32/32','26','6','32','32','74,435 → 67,119','10 → 8'],['4B','32/32','24','12','30','31','97,025 → 72,832','17 → 11']]),
'## 执行记录',
'首次驱动于北京时间 2027-01-01 17:23:48 启动，18:06:02 在 GPU 1 观察到第二个计算进程，约 382 MiB。原驱动自动停止，退出码 1。保留 555 条正式回执，全部留在隔离目录，不计入新表。重新核验后另建批次，部署清单逐字节相同。后续用户授权共卡，但最终批次未触发共卡恢复，未混用两批计时。',
'验收批次 18:10:05 启动，20:50:03 结束，墙钟约 2 小时 39 分 59 秒。从首次启动计约 3 小时 26 分 16 秒。资格 295.15 秒，短题 5,590.41 秒，8K 3,553.86 秒，其余为准备和审计。驱动与 12 次引擎执行均正常退出。遥测 2,311 次，最大间隔 4.16 秒，无缺报或多进程样本。采样无法排除极短争用。实测结束时两卡利用率为零。',
md(['设备','峰值显存 MiB','最高温度 °C','功率峰值 W','高负载 SM 最低/中位/最高 MHz','高负载低于 2600 MHz'],[['GPU 0 · 9B','24,153','78','441.55','2,505 / 2,670 / 2,700','21/2,115'],['GPU 1 · 4B','14,450','76','386.43','2,610 / 2,700 / 2,730','0/1,196']]),
'高负载定义为 GPU 利用率至少 90%。9B 的 21 次低频样本均在 8K 阶段，保留全部数据。现有采样未记录每次频率变化的硬件原因，不能据此断定热降频或给出校正后的吞吐。',
'## 复核',
'服务器二次评分与本地校验通过。包内 verify.py 核对 6 个汇总对照与 30 个分任务对照，另用 paired_metrics.py 从逐请求数据重算所有 540 个相对变化和 90 个解码区间。intervals.csv 同时给出端到端与机制指标的逐项区间。',
'结果包 SHA-256 为 `8871a8c938d8f39cc97cb72d86a7d91a69042b8cb6f247833ef74b6083a4c4f8`。']
(here/'REPORT.zh.md').write_text('\n\n'.join(out)+'\n')
