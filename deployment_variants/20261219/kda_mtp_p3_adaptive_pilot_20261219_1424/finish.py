"""Create a Chinese report only after the independent audit succeeds."""
import csv,sys,json
from pathlib import Path
d=Path(sys.argv[1])
def rows(p):return list(csv.DictReader(open(d/p)))
def cell(rs,**kw):return next(x for x in rs if all(x[k]==v for k,v in kw.items()))
def write(p,s):(d/p).write_text(s+'\n')
def table(r,fields,cn):
 lines=['| '+' | '.join(cn.split())+' |','|'+'---|'*len(fields.split())]
 for a in r:lines.append('| '+' | '.join(a[k] or '—' for k in fields.split())+' |')
 return '\n'.join(lines)
audit=json.load(open(d/'audit.json'))
assert audit['requests']==384 and audit['passed'] and audit['keys']==32
t=[None]+[rows('T'+str(i)+'_'+k+'.csv') for i,k in enumerate(('throughput','end_to_end','speculation','depth','controller','pairs'),1)]
p=rows('prefix_diagnosis.csv')
cfg=json.load(open(d/'training.json'))
qa=json.load(open(d/'qualification.json'))
bounds=rows('first_bounds.csv')
data=rows('requests.csv')
pairs=[x for x in t[6] if x['metric']=='decode' and x['pair'] in ['C/B','D/C','E/C','F/E','F/D','F/B']]
assert all(x['can_continue_after_1']=='no' for x in bounds)
S=['# Ling-3.0-tiny 自适应 MTP 首轮实验','## 结论']
for b in ('8K','32K'):
 rank=sorted([x for x in t[1] if x['band']==b and x['method'] in 'CDEF'],key=lambda x:-float(x['tok_s']))
 top=rank[0];code=top['method']
 pair=cell(t[6],band=b,pair=code+'/B',metric='decode')
 s=cell(t[1],band=b,method='B')
 S.append(f"**{b}** 的 Fixed-2 为 {s['tok_s']} tok/s。四组自适应中观测最高的是 {top['name']}，为 {top['tok_s']} tok/s，相对 Fixed-2 变化 {top['Fixed2_pct']}%，按题配对的 95% 区间为 [{pair['lo_pct']}%, {pair['hi_pct']}%]。这个事后排名未经多重比较校正。")
S.extend(['首枚决策已经锁定最终深度。四折中第三枚草稿的连续接受预测上界为 31.4%–32.1%，第三枚回本需要 39.2%–45.8%。后续连续接受预测不递增，深度线性收费，最优动作到不了第三枚。11 规则因此总选两枚，01 可以选一枚。相同停止规则下，上限 4 和 15 的动作空间在这批拟合参数下等效。见 [首步边界](first_bounds.csv)。',
'作为下一次内部诊断只需保留 F 即 01、最大 4，能同时检查首枚立即停止和提前锁定。生产使用以 Fixed-2 为参照。首步无法继续观察长链，现有开发集不足以支持进入正式外部基线对比。'])
S.extend(['## 方法与验收',
'沿用 P2.7，单张普通 RTX 4090、SGLang 0.5.19、TP1、batch 1。BF16 权重与全历史 KV，FP32 递归状态。A 用对齐的 A1 单步解码。B 至 F 用原生 MTP、32 槽 ReplaySSM，目标验证与提交后草稿延伸均为 16 路 Split-KV。温度 0，top-k 1，seed 1，最多 4096 个新 token，遇 EOS 停。每题六组各跑两次，第二遍反序。计时纳入动作计算、读回、切图、验证及状态提交。首个非空流式包排除在纯解码之外。每格取实际 token 与墙钟总和之比。',
f"32 题中 8K 和 32K 各 16 题，各有 8 道低熵与 8 道高熵。{audit['requests']} 条请求逐 token、长度和停止原因均与对应 A1 一致。复算核对 {audit['spec_rounds']} 个投机轮。最终独立短测有 {len(qa['branches'])} 个快照和 {sum(len(x['branches']) for x in qa['branches'])} 个分支，覆盖 1、2、3、4、15 枚、相邻切换、首拒、中拒、全接受、拒绝后缀替换、卷积和双侧 KV。首次接口不匹配的失败及修复见 [运行记录](history.md)。",
f"训练按题做四折交叉验证。P2.7 的 470 个不重复起点保留 461 个严格起点，覆盖 31 题。因长链极少，另用 128 道原训练题采集了 {cfg['extra']} 个未截尾的 Ling 前缀，训练、开发题号与内容哈希无交集。每折仅拟合其训练题及补采部分。费用只来自 P2.7 对应训练折。两档、各熵类别均未打开独立留出集。预测器采用草稿已观察位置的最高概率，线性分类头估计连续接受，累计最小值约束单调性。C5 线性成本用秒乘训练折的固定深度最大 tok/s。11 规则即时停止会多提一枚并锁定。01 在第一枚允许立刻停止。两者遇到已经决定再提一枚时都直接锁定。",
'对未来位置混合统计，BCE 为 {:.3f}，Brier 为 {:.3f}，AUROC 为 {:.3f}。不同位置的基准接受率差别很大。单看首枚预测第二、三枚的 AUROC 分别为 {:.3f} 和 {:.3f}。无正例的位置不报 AUROC，详见 [逐位置指标](predictions.csv)。'.format(*[cfg['future'][s] for s in ('BCE','Brier','AUROC')],*[float(cell(rows('predictions.csv'),observed='1',j=j)['AUROC']) for j in ('2','3')])])
for i,title,fields,cn in [
(1,'纯解码吞吐','band name tok_s AR_pct Fixed2_pct','长度 方法 tok/s 相对AR% 相对Fixed-2%'),
(2,'端到端吞吐','band name tok_s AR_pct Fixed2_pct mean_ttft_s mean_request_s','长度 方法 tok/s 相对AR% 相对Fixed-2% 首包秒 每题秒'),
(3,'投机效率','band method rounds k L N accept_pct ms_round ms_token','长度 方法 轮数 平均提议 平均接受 实交/轮 接受率% ms/轮 ms/token'),
(4,'实际深度分布','band method k1_pct k2_pct k3_pct k4_pct k5plus_pct','长度 方法 1枚% 2枚% 3枚% 4枚% ≥5枚%'),
(5,'独立控制开销','band method starts feature_us_check predict_us_check cost_us_check decision_us_check host_read_wait_us_check switch_host_us_round checks_round checks_per_1k live_minus_preset_us','长度 方法 前缀数 特征 预测 成本 决策 读回等待 切图 检查/轮 检查/千token 在线减预定'),
(6,'按题配对','band pair candidate base lift_pct lo_pct hi_pct wins median_pct','长度 对照 候选tok/s 基线tok/s 提升% 下界% 上界% 胜题数 题中位%')]:
 S.extend([f'## 表 {i}　{title}',table(t[i] if i!=6 else pairs,fields,cn)])
 if i==1:S.append('表中顺序依次为 A、B、C、D、E、F。两次重复一起计入，不增加独立题数。')
 if i==5:S.append('时间均为微秒。特征至读回按每次检查，切图与在线减预定按每轮。GPU 事件与主机读回等待存在重叠，不可相加。诊断取每题前部第 1、4、8 轮的可用快照，恢复在计时外。预定重放仍保留原分段图及相同提议量。另列同深度原生路径与 Fixed-2，见 [分项](T5_controller.csv)。')
 if i==6:S.append('按长度和熵分层，每题的两次运行一起重采样 10,000 次，列出 95% 区间。胜题数分母 16。端到端配对另见 [配对数据](T6_pairs.csv)。')
S.extend(['## 为什么没有充分利用长链',table(p,'band method starts fixed2 choice gain_pct oracle_pct budget_us chosen1 optimal1 hit1 chosen34 optimal34','档位 方法 起点数 固定两枚 无控制开销 提升% 理想上限% 回本预算µs 选1 应选1 命中1 选3或4 应选3或4'),
'诊断对全部严格起点去重，合并 P2.7 两种锚点，使用原生固定分支实测成本。与旧表只看一组锚点的分母不同。每个前缀以同一输入比较，事后最优按总提交数除以总秒数最大化。这个上限不代表在线速度。'])
for b in ('8K','32K'):
 a=cell(p,band=b,method='F');u=cell(t[5],band=b,method='F');v=cell(t[6],band=b,pair='F/E',metric='decode')
 S.append(f"{b} 的 01 短链规则在严格起点中选 1 枚 {a['chosen1']} 次，其中 {a['hit1']} 次与事后选择相符。选 3–4 枚共 {a['chosen34']} 次，事后本可利用 {a['optimal34']} 次。忽略控制开销只有 {a['gain_pct']}% 的总体提升，每轮仅能承担 {a['budget_us']} µs。独立前缀实测控制器比预定相同深度多 {u['live_minus_preset_us']} µs/轮。自然生成 F/E 相差 {v['lift_pct']}%，区间 [{v['lo_pct']}%, {v['hi_pct']}%]。")
S.append('没有选择 5 枚及以上的轮次，故没有可测的过长链浪费。若用真实接受数替代预测并保留线性价格，严格起点的事后收益见 perfect_accept_C5_pct。这是定位预测与费用误差的诊断。在线主结果仅使用当时可见信息。短链规则的净收益以配对区间为准，跨阶段样本不得直接相减。')
write('REPORT.md','\n\n'.join(S))
write('README.md','\n\n'.join(['# KDA P3.0–P3.1','[研究报告](REPORT.md) · [协议](protocol.json) · [方法](methods.json) · [独立复核](audit.json) · [运行记录](history.md)','[逐请求](requests.csv) · [逐轮决策](rounds.jsonl.gz) · [独立诊断](diagnostics.jsonl.gz) · [状态验证](qualification.json) · [会话](sessions.csv)','[吞吐](T1_throughput.csv) · [端到端](T2_end_to_end.csv) · [投机效率](T3_speculation.csv) · [深度](T4_depth.csv) · [开销](T5_controller.csv) · [配对](T6_pairs.csv)','[训练](training.json) · [模型](models.json) · [成本](costs.csv) · [首步上界](first_bounds.csv) · [同前缀复算](prefix_diagnosis.csv)']))
print('REPORT ready')
