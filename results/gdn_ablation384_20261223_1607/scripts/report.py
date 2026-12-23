"""Create the Markdown report and English LaTeX booktabs from independent tables."""
from check_raw import ROOT, DATA, TABLES, load,save
from analyze import BASE, MODELS, CORE, pairs
import json,math,statistics,hashlib,csv
from pathlib import Path
def read(p):return json.loads(p.read_bytes())
def cols(f):return list(load(TABLES/f))
def three(v):return f'{float(v):.3f}'
def pct(x):return f'{float(x):+.3f}'
def ci(x,lo='lo95',hi='hi95'):return f"[{pct(x[lo])}, {pct(x[hi])}]"if x[lo]else '—'
def outcome(x):return '支持正收益' if float(x['lo95'])>0 else ('支持负收益' if float(x['hi95'])<0 else '方向未定')
def md(headers,rows):
 def line(r):return '| '+' | '.join(map(str,r))+' |'
 return '\n'.join([line(headers),line(['---']*len(headers)),*map(line,rows)])
def tex(caption,headers,rows,label):
 def line(r):return ' & '.join(str(q).replace('—','--').replace('%',r'\%')for q in r)+r' \\'
 return '\n'.join([r'\begin{table*}[htbp]',r'\centering\small',r'\caption{'+caption+'}',r'\label{tab:gdn384-'+label+'}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{ll'+'r'*(len(headers)-2)+'}',r'\toprule',line(headers),r'\midrule',*map(line,rows),r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
def main():
 report=[];texs=[];add=report.append
 arms=MODELS['4B']
 th={(x['model'],x['context'],x['arm']):x for x in cols('throughput.csv')}
 effects={(x['model'],x['scope'],x['metric'],x['numerator'],x['denominator']):x for x in cols('effects_independent.csv')}
 def e(m,a,b,g='all',mtr='decode'):return effects[m,g,mtr,a,b]
 def val(m,g,a,k):return three(th[m,g,a][k]) if (m,g,a)in th else '—'
 checks=read(DATA/'gate.json');meta=read(DATA/'environment.json');verify=read(TABLES/'consistency.json')
 cv=read(DATA/'coverage.json');r=list(load(ROOT/'receipts_384.csv'))
 assert len(r)==384 and cv['verified']==384
 sumq=lambda n:sum(x[n]for x in checks)
 fixed=read(ROOT/'static_curves.json')['curves']
 add('# Qwen3.5-9B 与 4B 自适应 MTP 的组件消融')
 add('32 道已曝光开发题，两个模型共 384 条新请求。每张普通 RTX 4090 测 16 道题，先测 9B，再测 4B。同题在同卡上连续轮换方法。每个方法每题一次，置信区间反映题间差异，未覆盖硬件系统偏移和独立重复的计时波动。')
 add('## 主要发现')
 for m in MODELS:
  s='，'.join(f"{a}/{b} {pct(e(m,a,b)['gain_pct'])}%（{outcome(e(m,a,b))}）"for a,b in pairs(m))
  add(f"**{m}**　{s}。")
 add('判读使用逐项 95% 区间。八项核心对照同时检验的结论见下表。分档绝对吞吐将两卡的 token 总数除以总秒数。相对收益先在每卡、每档求吞吐比，再等权取几何平均，不能把两列汇总速度直接相除代替。')
 for metric,title,subtitle in [('tps','纯解码','Decode throughput excluding the first packet'),('e2e','含预填充端到端','End-to-end throughput including prefill')]:
  tab=[[m,g,*[val(m,g,a,metric) for a in arms]]for m in MODELS for g in ('8K','32K','all')]
  add('## '+title+'吞吐（tok/s）');add(md(['模型','输入',*arms],tab))
  texs.append(tex(subtitle+' in tokens/s. Each context uses 16 prompts. Dashes indicate arms outside the design.',['Model','Context',*arms],tab,metric))
 add('## 逐题配对结果')
 add('动态预测对照保持相同特征和判断路径，只将 F1b 输出换成训练侧的静态连续接受概率。TAU40 只将未来一枚的边际价格改为历史校准值 0.4。C500 与 NOLOCK 只在有后续判断机会且当前最佳深度恰好多一枚时改变锁定。M1 与 C500 的差异是当前最优立即停止时是否再补一枚。两项停止动作是嵌套对照，不能相加。')
 for m in MODELS:
  tab=[]
  for a,b in pairs(m):
   x=e(m,a,b)
   tab.append([m,a+'/'+b,*[pct(e(m,a,b,g)['gain_pct'])for g in ['8K','32K','all']],ci(x),ci(x,'lo_bonf8','hi_bonf8'),'/'.join(x[k]for k in ('wins','ties','losses')),pct(e(m,a,b,'all','e2e')['gain_pct'])])
  add(md(['模型','分子/分母','8K %','32K %','综合 %','95% 区间','99.375% 同时校正','胜/平/负','端到端 %'],tab))
  texs.append(tex(m+r' paired changes in percent. The last column reports aggregate end-to-end change. Bonferroni intervals cover eight primary comparisons.',['Model','Contrast','8K','32K','Overall','95% CI','99.375% CI','W/T/L','E2E'],tab,'contrasts-'+m))
 sig=[x['model']+' '+x['numerator']+'/'+x['denominator']for x in effects.values()if x['lo_bonf8'] and (float(x['lo_bonf8'])>0 or float(x['hi_bonf8'])<0)]
 add(('八项校正后仍能确定方向的比较为'+'、'.join(sig) if sig else '八项校正后均无法确定方向')+'。4B 的 M1/V3 和 M2/M1 是同批次次要复核。完整分档区间、端到端区间和胜平负见 [配对结果](tables/effects_independent.csv)。')
 add('## 提案、接受、交付和控制器')
 add('k 为提议枚数，L 为引擎返回的连续接受枚数，N 为首包后实际交付量，计入目标补发并按 EOS 或上限裁剪。均值按有交付记录的轮次汇总。验证总次数另外包括没有交付的尾轮。每千枚读回包含每轮首次判断，额外读回只数该轮第二次起的判断。')
 for m,aa in MODELS.items():
  tab=[]
  for g in ['8K','32K']:
   for a in aa:
    x=th[m,g,a]
    tab.append([g,a,*[three(x[n])for n in ('mean_k','mean_l','mean_n','ms')],x['verify'],three(x['verify_per_1k']),three(x['reads_per_round']),three(x['wait_ms_per_round']),three(x['switch_us_per_round'])])
  add('### '+m);add(md(['输入','方法','k','L','N','ms/轮','验证数','验证/千枚','判断/轮','读回等待 ms/轮','切图 µs/轮'],tab))
  texs.append(tex(m+r' proposal and delivery statistics. Wait is host time at action readback and overlaps GPU work. Switch times are in microseconds per round.',['Ctx','Method','$k$','$L$','$N$','ms/round','Verify','V/1K','Reads','Wait ms',r'Switch $\mu$s'],tab,'rounds-'+m))
 add('轮时采用首包后的总秒数除以有交付轮数，和真实交付量严格同分母。读回等待记录主机取动作时阻塞的墙钟，可能包括尚未完成的草稿计算，不能视为控制器独占成本，也不再加回总轮时。切图为主机选择执行图的时间。短题另用 CUDA Event 观察特征与判断，见 [资格诊断](tables/probe_events.csv)，不并入正式计时。正式阶段未增加读回、Event 或逐轮写盘。')
 add('### 控制器单独诊断与正式读回')
 diag=cols('probe_events.csv');tab=[];probes=[]
 for m,aa in MODELS.items():
  for a in aa:
   q=[z for z in diag if z['model']==m and z['arm']==a];n=sum(int(z['n_reads'])for z in q)
   f,p=(sum(float(z[v+'_us_per_decision'])*int(z['n_reads']) for z in q)/n for v in ('feature','predict'))
   x=th[m,'all',a]
   probes.append(dict(model=m,arm=a,probe_reads=n,feature_us=f,predict_us=p,formal_reads=x['decisions'],formal_wait_us=x['wait_us_per_read'],reads_per_1k=x['reads_per_1k'],extra_reads_per_1k=x['extra_per_1k']))
   tab.append([m,a,n,three(f),three(p),x['decisions'],three(x['wait_us_per_read']),three(x['reads_per_1k']),three(x['extra_per_1k'])])
 save(TABLES/'controller.csv',probes)
 add(md(['模型','方法','短测判断数','特征 µs/次','预测 µs/次','正式判断数','等待 µs/次','读回/千枚','额外读回/千枚'],tab))
 add('特征和预测列按资格短题的实际判断次数加权，记录的是 CUDA Event 区间，可能包含调度空隙。正式读回等待用主机时钟，包含与草稿计算重叠的等待。额外读回指每轮第一次之后的判断。没有采集无控制器且动作相同的正式反事实路径，因此无法在本轮识别净控制器开销。')
 texs.append(tex('Controller diagnostics. Feature and prediction intervals use separate short probes. Host readback waits in timed runs include outstanding draft work.',['Model','Arm','Probes',r'Feature $\mu$s',r'Predict $\mu$s','Reads',r'Wait $\mu$s','Reads/1K','Extra/1K'],tab,'controller'))
 add('## 吞吐变化来自哪里')
 tab=[]
 for x in cols('decomposition.csv'):
  if x['scope']!='all':continue
  tab.append([x['model'],x['numerator']+'/'+x['denominator'],pct(x['delivery_pct']),pct(x['round_cost_pct']),pct(x['gain_pct'])])
 add(md(['模型','对照','每轮交付变化 %','每轮时间变化 %','解码吞吐变化 %'],tab))
 texs.append(tex('Relative changes in percent. Throughput ratio equals delivery ratio divided by round-time ratio, using identical cell weights.',['Model','Contrast','Delivered/round','Time/round','Throughput'],tab,'components'))
 add('轮时变化为正表示更慢。按四个卡与长度组合等权计算，吞吐倍数等于交付倍数除以轮时倍数。各分档和原精度复核差值见 [分解](tables/decomposition.csv)。')
 add('## 控制器是否真正分开')
 rows=[]
 for x in cols('actions_matched.csv'):
  if x['context']!='all':continue
  rows.append([x['model'],x['first']+'/'+x['second'],x['matched'],x['action_diff'],x['k_diff'],x['read_diff'],x['submit_diff'],x['different_keys']+'/'+x['keys']])
 add(md(['模型','对照','相同起点','动作串不同','最终 k 不同','读回数不同','交付数不同','有动作差异的题'],rows))
 add('相同题目的首次分包和所有交付 token 均已与该模型的 A1 对齐。按已交付长度匹配两方法共同经过的轮首，比较下一段动作串、最终深度和交付量。未对齐的轮首不参与此诊断，正式吞吐始终保留所有请求。这里只判断行为是否变化，不将交集上的差异视为随机化因果效应。')
 add('STATIC 从独立的 128 道训练题取 2,852 个有效前缀。8K 和 32K 分别取 1,382 和 1,470 个，按前缀等权。各档实际平均深度为 '+val('9B','8K','STATIC','mean_k')+' 与 '+val('9B','32K','STATIC','mean_k')+'。保留逐次特征、预测和读回开销，只估计动态预测信息的价值。真实深度频率见 [深度表](tables/depth.csv)。')
 add('## 正确性和异常')
 add(f"资格阶段以原同卡短题检查 {sumq('rounds'):,} 轮，首拒 {sumq('first')} 次、部分接受 {sumq('partial')} 次、全接受 {sumq('full')} 次，合并 {sumq('flush')} 次、环回绕 {sumq('wrap')} 次。四个模型与设备组合均覆盖 1、15 枚，穷举 {sumq('mapping'):,} 个动作，CPU、GPU 与图对照 {sumq('parity'):,} 次，真实短题对照 {sumq('actions'):,} 次判断。m=2 且最佳为 3 时 C500 返回 3，NOLOCK 返回 −1。")
 add(f"正式 9B 160 条、4B 224 条，每卡 192 条。{sum(x['stop']=='stop' for x in r)} 条自然停止，{sum(x['stop']=='length' for x in r)} 条触顶。所有 384 条与各自同卡同模型 A1 逐 token、长度和停止原因一致。共 {cv['emitting']:,} 个有交付轮，另有 {cv['nonemitting']} 个未交付尾轮，裁去 {cv['clipping']} 枚。记录与核对范围只限本面板。")
 add('原始资格测试发现当全部预测值恰为 0.4 时，FP32 累计效用与累计价格相减会破坏数学平局。最终 TAU40 将 m 处公共效用减掉，累积未来各项的 s[j]−0.4，首项为零，按最大值首次出现的位置取短。该对照保留了原特征和预测头，计分算子的计算顺序与 M1 有这一处差异。两模型每卡重新核验 84 个边界组合。M1 未改。初始诊断排除在正式数据外。详细记录见 [异常清单](ANOMALIES.md)。')
 add('## 环境与统计协议')
 add('正式作业包括切换模型共耗时 51 分 16 秒，两卡均已释放。每 20 秒独立采样。利用率高于 80% 的样本中，9B 两卡的 SM 频率中位数分别为 2,625 与 2,715 MHz，4B 为 2,625 与 2,730 MHz。因此保留原卡配对，不能按绝对吞吐直接比较卡间优劣。见 [监控汇总](tables/hardware.csv)。')
 add('核对 9B 的 13 份模型文件及 16 份运行时文件，4B 的 10 份模型文件及 11 份运行时文件，均匹配各自历史摘要。各卡逐一比对 15 个 MTP 权重张量。PyTorch 2.9.1+cu128、CUDA 12.8、Triton 3.5.1，完整版本见 [指纹](tables/fingerprints.json)。')
 add('基准提交 bb4bff9792fa0a50ff3f4f74e4e292d721cc71e4。两张普通 RTX 4090，SGLang 0.5.19，每卡 TP1、batch 1。BF16 权重和完整 KV，FP32 GDN，ReplaySSM 32 槽，验证与草稿延伸各 32 路分组 Split-KV，保留空分片保护、aligned2 及 CUDA Graph。原生 NEXTN，top-1 单链，深度上限 15，实际验证宽度 k+1，关闭前缀复用。沿用已冻结的非思考输入、greedy、seed 1，自然 EOS 或 4,096 枚停止。')
 add('主指标剔除首个非空包及此前用时。端到端从提交到流关闭。固定分层为 GPU × 输入档 × 熵组，共八层，每层四题有放回抽取，所有方法共享同题权重。使用 PCG64、seed 446、10,000 次整题配对 Bootstrap，百分位法。八个综合主对照各用 99.375% 区间控制家族错误率。')
 add(f"独立复算从分包、逐轮和请求关闭时间恢复总量，匹配任务包的 {verify['comparisons']} 项统计，最大绝对差 {verify['max_abs_delta']:.3g}。部署指纹、逐题数据和重跑入口见 [环境](data/environment.json)、[请求](receipts_384.csv)、[复现](REPRODUCE.md) 与 [英文三线表](tables.tex)。")
 if (ROOT/'DECISIONS.md').exists():add((ROOT/'DECISIONS.md').read_text().rstrip())
 (ROOT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
 (ROOT/'tables.tex').write_text('% Requires booktabs. Percentages and rates are rounded only here.\n'+'\n\n'.join(texs)+'\n')
if __name__=='__main__':main()
