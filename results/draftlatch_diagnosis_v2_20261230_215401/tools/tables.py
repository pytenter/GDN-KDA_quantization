"""New panel only. Produce a compact, independently reproducible results appendix in Chinese."""
import csv,statistics,sys,collections,math,json
from pathlib import Path as P
from statistics import mean,median
src,dst=map(P,sys.argv[1:3])
def get(n):return list(csv.DictReader((src/(n+'.csv')).open()))
def take(n,*filters):
 return [r for r in get(n)if all(r[f]==v for f,v in filters)]
def by(n,**kw):
 rows=take(n,*kw.items());assert len(rows)==1,(n,kw,len(rows));return rows[0]
def join(rows,names):return [float(rows[x])for x in names.split()]
def txt(x):
 if isinstance(x,float):return f'{x:.3f}'
 return str(x)
out=[]
def title(x):out.extend(['',x,''])
def table(header,items):
 labels=header.split()
 def row(q):assert len(q)==len(labels);out.append('|'+'|'.join(map(txt,q))+'|')
 row(labels);row(['---']+['---:']*(len(labels)-1))
 for q in items:row(q)
 out.append('')
models=['9B','4B'];arms=['A','SVIP','Step'];four='ABCD'
out.append('# V2 实测分表')
title('## 自然计时')
title('首包后总交付数除以总秒数，单位 tok/s。每档两题，MT 绑定两轮。综合为四基准等权几何平均，SPEED 各占八分之一。A 为 single104，Step 为新环境的逐步停止。')
rows=[]
for m in models:
 for a in ['AR']+arms:
  tab=[float(by('actual',panel='base',model=m,rep='pool',arm=a,task=t)['tps'])for t in ('MT','GSM','HE','8K','32K')]
  z=by('new_macro',panel='base',model=m,rep='pool',arm=a)
  rows.append([m,a,*tab,*join(z,'tps_geo ratio_to_base')])
table('模型 方法 MT GSM8K HumanEval 8K 32K 综合 对AR倍率',rows)
title('比较表按整题聚合，MT 以一场对话判胜。逐题剔除后用原权重重算，保留全部原始测量。区间只表示变化范围，三次重复没有增加独立样本数。')
table('模型 比较 A获胜题数 综合增益% 去一题最低% 去一题最高% 单遍最低% 单遍最高%',[[r['model'],'A/'+r['ref'],r['wins']+'/'+r['n_units'],*join(r,'gain_pct loo_min_pct loo_max_pct rep_min_pct rep_max_pct')]for r in get('stability')])
title('下表改用所有输入的总量比，长输出权重更高，仅用于说明实际工作量。L 为引擎连续接受数，N 为实际交付，末轮受 EOS 或上限裁剪。MTP 调用指种子以后的逐枚草稿图。')
table('模型 路径 首包后交付 tok/s 交付轮 验证次数 平均k L N 毫秒/轮 判断/千枚 MTP调用/千枚',[[r['model'],r['arm'],r['N'],float(r['tps_pooled']),r['rounds'],r['verifications'],*join(r,'avg_k avg_L avg_N ms decisions_1k mtp_1k')] for r in get('volume') if r['arm']!='AR'])
title('## 同候选四路实验')
title('每种负载各一条输入。A 保留原有重叠，B 增加计算，C 只等事件，D 增加计算并读回。正数表示耗时增加。总量列按所有轮次或触发轮次归一。等权列先按负载求时间差与轮数之比再加权。末列是前一路的实际吞吐相对后一路的变化，两种分母分别复算。')
rows=[]
for m in models:
 for d in ('B-A','C-A','D-B','D-A','D-C'):
  z=by('pair_cost',model=m,diff=d,task='pool',rep='pool')
  w=by('weighted_cost',model=m,diff=d,rep='pool')
  reps=[float(r['us_event'])for r in take('weighted_cost',('model',m),('diff',d))if r['rep']!='pool']
  assert len(reps)==3
  rows.append([m,d,z['n'],z['added'],*join(z,'us_round us_event'),*join(w,'us_round us_event'),min(reps),max(reps),float(w['delta_tps_pct'])])
table('模型 差值 交付轮 触发轮 总量μs/轮 总量μs/触发 等权μs/轮 等权μs/触发 单遍最低μs/触发 单遍最高μs/触发 等权吞吐变化%',rows)
title('分负载的每触发轮时间差，单位 μs。每一行只有一道题。')
table('模型 负载 B−A C−A D−B D−A D−C',[[m,t]+[float(by('pair_cost',model=m,rep='pool',task=t,diff=d)['us_event'])for d in ('B-A','C-A','D-B','D-A','D-C')]for m in models for t in ['MT','GSM','HE','8K','32K']])
title('## 诊断遍的时间线')
title('对齐 GPU 末枚完成为 0。元数据起点为 CPU 进入 eagle_prepare_for_verify，相对时间为负表示提前。重叠为元数据的 CPU 区间与末枚草稿的 GPU 区间的交集。提前提交率按 CPU 调用目标图包装器是否早于末枚完成计算。最后两列为 GPU 末枚完成到 GPU 进入目标图的平均和中位间隔。时间单位为 μs。')
table('模型 k 路径 轮数 元数据起点 元数据用时 元数据重叠 提前提交率% 图间隔 中位间隔',[[r['model'],r['depth'],r['arm'],r['n'],*join(r,'relative_us meta_us meta_overlap_us'),float(r['submit_before'])*100,*join(r,'target_gap_us median_gap')]for r in get('meta_overlap')])
title('每轮差值先做同轮配对。各列为前一路减后一路，均为 μs。主机段重叠按整个验证前准备期间计算，包含元数据和调度，不能与上表元数据重叠相加。')
table('模型 k 差值 轮数 间隔差 中位差 CPU准备差 主机段重叠差 末枚图差 验证图差',[[r['model'],r['k'],r['diff'],r['n'],*join(r,'last_gap median_gap cpu_prep prep_covered last_device verify_graph')]for r in get('trace_diff_us')])
title('下表为两种模型的普通 AR，每 token 平均 μs。图间周期按同请求的相邻两个图起点估计。提交周期按主机调用点计算。Event 等待只统计结果处理内的显式同步。')
table('模型 输出数 图内 采样 采样结束至下图 图间周期 CPU提交周期 图提交 结果处理 其中Event等待',[[z['model'],z['n'],*join(z,'graph sampler post_sample start_gap submit_gap graph_submit process host_wait')]for z in get('ar_trace_us') if z['scope']=='all'])
title('独立 4B 普通 AR 短题探针。221 个解码步骤，220 个相邻间隔。起止相对上一步 GPU 采样完成，单位 μs。load、metadata、ff 逐层嵌套。inter_graph 行取设备侧采样结束至下图开始，和其他区间重叠。')
table('范围 间隔数 平均耗时 中位耗时 起点 终点 与上轮重叠 采样后耗时',[[z['label'],z['pairs'],*join(z,'host_us p50_us start_rel_us end_rel_us prior_overlap_us post_sample_us')]for z in get('ar_replay_breakdown')])
title('以下每格为每千个实际输出的调用数 / 每次 μs / 每千枚累计 ms。采用所有诊断轮总量。验证图后至返回合在一起，覆盖接受和部分状态操作。图中其他状态工作未单独拆出。各项有调度和重叠，不能相加充当完整墙钟。')
rows=[]
for m in models:
 for a in arms:
  cells=[]
  for s in ('mtp','feature','predict','last_gap','verify_graph','accept_commit','extend_graph'):
   r=by('per_1k',panel='base',model=m,scope='all',arm=a,stage=s)
   cells.append(' / '.join(map(txt,join(r,'calls_per_1k us_per_call ms_per_1k'))))
  rows.append([m,a,*cells])
table('模型 路径 逐枚草稿图 特征 判断图 末枚至验证 验证图 验证图后 延伸图',rows)
title('判断结果实际用于发射下一枚时，取 GPU 判断结束到 GPU 下一草稿图开始的间隔，单位 μs。剔除末次停下后不再生成的判断及 k=15 时无判断的固定动作。CPU 返回前包含了设备到主机的传递和线程唤醒。继承等待是首个等待早于当前 GPU forward 开始的时段占全部 CPU 等待之比。')
table('模型 路径 有效边 间隔/次 间隔/轮 CPU返回前/轮 返回至下图/轮 继承等待%',[[r['model'],r['arm'],r['continuations'],*join(r,'us_continuation decision_to_mtp_us_per_round until_cpu_return_us_per_round return_to_next_us_per_round wait_inherited_pct')]for r in get('continuations') if r['scope']=='all'])
title('### 单独的 4B 首题图内探针')
title('一次请求，45 轮、196 次草稿推进。按时间戳相邻区间取均值，单位 μs。额外同步只存在于这条诊断请求。')
table('区间 观测数 均值 中位数 总时长占比%',[[r['metric'],r['n'],*join(r,'mean_us median_us share_pct')]for r in get('component_mean')])
title('### 运行资源')
title('利用率至少 80% 时的样本均值，采样周期约 4 秒。显存取各阶段全程采样最大值。采样无法排除所有瞬时抖动。')
table('模型 阶段 活跃样本 SM频率MHz 显存频率MHz 功率W 温度℃ 峰值MiB',[[r['model'],r['stage'],r['n'],*join(r,'sm_MHz mem_MHz power_W temp_C'),r['peak_MiB']]for r in get('telemetry_active')])
dst.write_text('\n'.join(out).strip()+'\n')
