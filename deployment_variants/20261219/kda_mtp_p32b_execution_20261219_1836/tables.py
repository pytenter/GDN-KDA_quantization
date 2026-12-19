from statlib import *
def build(d):
 parts=['# Ling-3.0-tiny 自适应草稿执行实验 P3.2b','单位为实际交付 tok/s、毫秒或微秒。增益按总量比计算。区间是按题分层配对抽样 10,000 次的 95% 百分位区间。每档各 8 道高熵和 8 道低熵题。跨零时不确认稳定加速。']
 def display(label,file,cols,note='',include=lambda r:True):
  xs=rows(d/file)
  def convert(x):
   try:return float(x) if any(i in x for i in '.eE') else x
   except ValueError:return x
  if label:parts.append('## '+label)
  if note:parts.append(note)
  parts.append('['+file+']('+file+')')
  parts.append(table([{k:convert(v) for k,v in t.items()} for t in xs if include(t)],cols))
 def live(label,file):
  display(label,file,dict(band='长度',method='方法',requests='请求',decode_tps='解码',gain='相对基线 %',gain_low='下界',gain_high='上界',e2e_tps='端到端',e2e_gain='端到端 %',ttft_ms='首包 ms',latency_ms='请求 ms',ms_round='ms/轮',peak_alloc_GiB='峰值 GiB'),
   '表 1 对照原生两枚，表 8 对照分段两枚。峰值为 PyTorch 已分配峰值，包含持久池。显存预留、温度与时钟另见 CSV。')
  display('',file,dict(band='长度',method='方法',rounds='轮数',accepted_round='接受/轮',delivered_round='交付/轮',accept_pct='接受 %',k1_pct='一枚 %',k2_pct='两枚 %',k3_pct='三枚 %',calls_round='调用/轮',calls_1k='调用/千枚',EOS='EOS',reference_equal='A1 一致'))
 live('表 1　固定两枚自然生成','T1_natural.csv')
 display('表 2　历史逐前缀配对','T2_previous.csv',dict(band='长度',policy='方法',k='最终 k',starts='起点',mean_us='平均 µs',median_us='中位 µs',p95_us='P95 µs',share_pct='开销占比 %'),'先在同起点、同策略、同重复上做实测差，再把三次差值平均。下表节选 EF0 至 EF3，文件保留其余历史策略。',lambda r:r['policy'] in ('EF0','EF1','EF2','EF3'))
 display('表 3　强制动作与自然动作','T3_forced.csv',dict(policy='策略',k='k',contrast='差值',starts='起点',wall_us='本组 µs',mean_us='差值 µs',median_us='差值中位',p95_us='P95',mean_us_low='下界',mean_us_high='上界'),'A 预定，B 只预测，C 只读第二枚结果，D 完整预测并读回后强制动作，E 在线决定。E 按自然动作分组，其他组在同一起点均强制两档。差值存在交互。A−A 一行显示基准墙钟。')
 display('表 4　独立事件诊断','T4_timeline.csv',dict(policy='策略',k='k',arm='组',n='起点',mtp2='第二枚',mtp3='第三枚',feature='特征',predict='分类',host_block='主机等',apply='切宽',build='构造',prep='预备',cpu_all='准备全段',stream_gap='流间隔',submit='发图',verify='验证图'),'均为微秒中位数。特征和分类以捕图内外部事件划分。主机准备全段从开始切换至调用目标图。流间隔从最后一个前置图结束到验证图发射前，含元数据算子，不能全算空闲。CPU、GPU 两条轴有重叠。')
 display('','cuda_gaps.csv',dict(turn='短测轮',k='k',arm='组',gap_us='图间隔 µs',busy_us='区间活跃',idle_us='区间无本进程活动',d2h_us='标量 D2H',graph_launches='发图次数'),'CUPTI 独立短测。按 CUDA correlation 关联图，统计最后一张前置图到目标图首个事件间的 GPU 活动并集。计入探针扰动，不能把这些时长加到正式计时。')
 display('表 5　逐步改变等待位置','T5_changes.csv',dict(method='候选',baseline='对照',k='k',starts='起点',saved_us='省时 µs',saved_us_low='下界',saved_us_high='上界',gain='吞吐增益 %',gain_low='下界',gain_high='上界'),'H 在两枚链构造后等待，M 在元数据准备后等待，O 在目标图发射前等待。每行是该步相对于指定对照的配对差，单项效果只在上述顺序下成立。')
 display('表 6　控制器开销','T6_cost.csv',dict(method='方案',k='k',prefixes='起点',mean_us='平均 µs',median_us='中位 µs',p95_us='P95 µs'),'相同深度对照，保留负差值。',lambda r:r['method'][0] not in 'PN')
 display('表 7　32K 严格同前缀回放','T7_replay.csv',dict(method='方法',k1_pct='一枚 %',k2_pct='两枚 %',k3_pct='三枚 %',N='交付',ms_round='ms/轮',overhead='额外 µs',free_tps='零额外成本',net_tps='实测',vs_P2='比分段 %',vs_P2_low='下界',vs_P2_high='上界',vs_DF0='比 DF0 %',vs_Native2='比原生 %'),'交付以 124 个起点各计一次。吞吐用 3 次实际总量除以 3 次总时间。P1、P2、P3 在本表仅指预定一、二、三枚。')
 display('','T7_replay.csv',dict(method='方案',budget_P2='持平分段 µs',budget_DF0='持平 DF0 µs',budget_pct1='超分段 1% µs',overhead='实耗 µs',overhead_low='下界',overhead_high='上界'),'以同动作预定墙钟为零成本参照。负预算表示只消除控制器开销也不够。')
 display('','history_signal.csv',dict(method='方案',real_third='第三枚有价值',take='选择追加',hit='追加且命中',wasted='追加未命中',missed='未追加但会命中',action_match_pct='决策吻合 %',brier='Brier'),'只用严格起点可核对的边际交付作为事后标签。')
 display('','oracle.csv',dict(pool='动作集',ex_post_tps='理想吞吐',over_P2='比分段 %',N='交付'),'离线上限。事后可见各动作耗时与交付，按总量之比优化。')
 live('表 8　32K 自然生成闭环','T8_online.csv')
 display('','closed_pairs.csv',dict(method='候选',baseline='对照',gain='增益 %',low='下界',high='上界'),'全部有方向的同题配对。')
 display('表 9　正确性与限制','T9_correctness.csv',dict(stage='阶段',check='核验',matches='计数',denominator='分母',remark='说明'),'自然输出、同起点有效状态与跨进程物理摘要分别报告。接受模式为同起点分支检查次数，不代表独立题。失败记录见 [恢复记录](RECOVERY.md)。')
 (d/'TABLES.md').write_text('\n\n'.join(parts)+'\n')
if __name__=='__main__':build(Path(sys.argv[1]))
