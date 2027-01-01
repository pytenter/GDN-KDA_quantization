from pathlib import Path
import csv, json, hashlib, datetime, math, sys
home=Path(__file__).resolve().parent
def read(name):
 with (home/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def js(name):return json.loads((home/name).read_text())
def f(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):+.3f}%'
def bound(r,lo='lo95',hi='hi95'):return f"[{float(r[lo]):+.3f}, {float(r[hi]):+.3f}]"
def rate(x,y):return f'{x}/{y}（{100*int(x)/int(y):.3f}%）'
def pair(r,k):return f"{f(r['svip_'+k])} → {f(r['dl_'+k])}"
def heading(a):
 emit('| '+' | '.join(a.split('/'))+' |','|---|'+'---:|'*a.count('/'))
def row(*xs):emit('| '+' | '.join(map(str,xs))+' |')
doc=[]
def emit(*x):doc.extend(x)
stages=js('extra/duration.json')
runtime=read('extra/runtime.csv'); engines=read('extra/engines.csv')
tele=js('share/telemetry.json'); assert len(engines)==12
phases=['02_holdout','01_pilot']
def effects(p):return {(x['model'],x['dataset'],x['metric']):x for x in read('share/'+p+'_effects.csv')}
def mech(p):return {(x['model'],x['dataset']):x for x in read('share/'+p+'_mechanism.csv')}
names={'RB':'RoleBench 英文指定角色','LF':'LongFact-Concepts','AH':'Arena-Hard v2 创意写作','GM':'三任务等权几何平均'}
H=effects(phases[0]);P=effects(phases[1])
emit('# DraftLatch 对 SVIP 的三任务同题测速','',
 '本地双 RTX 4090，GPU 0 固定 9B，GPU 1 固定 4B。下表以留题为主。初筛和留题在计时前冻结，不混合两阶段的观测。','')
for m in ['9B','4B']:
 h=H[m,'GM','decode'];hp=H[m,'GM','e2e'];p=P[m,'GM','decode']
 reproduced=sum(float(H[m,d,'decode']['lower_family'])>0 and float(P[m,d,'decode']['lower_family'])>0 for d in ['RB','LF','AH'])
 emit(f"- **{m}** 从初筛 {pct(p['gain_pct'])} 到留题 **{pct(h['gain_pct'])}**，留题配对 95% 区间 {bound(h)}%，端到端 {pct(hp['gain_pct'])}。两阶段六项校正后均为正的任务有 {reproduced}/3 项。")
emit('','RB 为英文角色扮演，LF 为长篇概念问答，AH 为创意写作。每次只处理一个请求。比较解码吞吐，未评测回答质量。','')
for ph in phases:
 e=effects(ph); q=mech(ph);hl=ph==phases[0]
 emit('## '+('留题复测 · 每模型 236 条题目记录' if hl else '初筛 · 每模型 118 条题目记录'),'',
 '### 纯解码与端到端相对增益','',
 '绝对速度及差额单位均为 tok/s。增益和区间均以 SVIP 为分母，区间内数字单位为 %。综合行按三任务速率各自取几何平均，差额为两个几何平均的差。','')
 heading('模型/任务/AR/SVIP/DraftLatch/差额/解码增益/配对 95%/六项校正/端到端增益')
 for m in ('9B','4B'):
  for d in names:
   a=e[m,d,'decode'];b=e[m,d,'e2e']
   row(m,d,*[f(a[k]) for k in ('ar_tps','svip_tps','dl_tps')],f"{float(a['delta_tps']):+.3f}",pct(a['gain_pct']),bound(a),bound(a,'lower_family','upper_family') if d!='GM' else '—',pct(b['gain_pct']))
 emit('','### 端到端速度、胜负与长度','',
 '胜率取有首包后交付的题数作分母。同题三法输出和终止一致，触顶与平均长度每题只计一次。','')
 heading('模型/任务/AR/SVIP/DraftLatch/端到端 95%/解码胜率/平局/负/触及 1,024/平均输出')
 for (m,d),z in q.items():
  b=e[m,d,'e2e']
  row(m,d,*[f(b[k]) for k in ('ar_tps','svip_tps','dl_tps')],bound(b),rate(z['wins'],z['valid']),z['ties'],z['losses'],rate(z['cap1024'],z['n']),f(z['mean_output']))
 emit('','### 每轮产出与代价','',
 '箭头左边是 SVIP，右边是 DraftLatch。解码速度之比等于每轮交付量之比除以轮时之比。轮时包含控制与读回等开销。','')
 heading('模型/任务/SVIP 只提一枚/平均深度/每轮交付/轮时 ms/交付变化/轮时变化/每千枚判断')
 for (m,d),z in q.items():
  row(m,d,f(z['svip_k1_pct'])+'%',*[pair(z,t) for t in ('depth','delivered','round_ms')],pct(z['delivered_gain_pct']),pct(z['round_time_gain_pct']),pair(z,'calls_1k'))
 emit('','### 顺序与首枚停止的关联','',
 '前两列按两种投机方法的执行顺序分组，报告组内总吞吐增益。后两列按同模型同任务每题 SVIP 的 k=1 轮数比例分组，报告逐题增益中位数，低组包含中位数。每道题只有一种顺序，以下差异可能受题目内容影响。','')
 heading('模型/任务/DraftLatch 先跑/SVIP 先跑/首停比例低组/首停比例高组')
 order={(r['model'],r['dataset'],r['first']):r for r in read(f'share/{ph}_ordering.csv')}
 early={(r['model'],r['dataset'],r['group']):r for r in read(f'share/{ph}_early_stop.csv')}
 for m,d in q:
  row(m,d,*[pct(order[m,d,a]['gain_pct']) for a in ('single104','svip-tuned')],*[pct(early[m,d,a]['median_gain_pct']) for a in ('lower','upper')])
 emit('')
emit('## 留题结果如何解读','',
'9B 在 236 条中胜出 221 条（93.644%），4B 胜出 231 条（97.881%）。两个模型的最高增益均出现在角色扮演。9B 每轮交付增加 14.061%–16.615%，轮时增加 11.013%–11.556%。4B 每轮交付增加 15.065%–16.922%，轮时增加 9.242%–9.570%。两者都用更多单轮时间换来更多交付，4B 的轮时相对增幅较小。', '',
'按两种投机方法谁先运行分组，六个任务组合在两种顺序下均保持正收益。分任务看，SVIP 只提一枚的轮次在角色扮演中最多，但在同一个任务内，首停占比较高的题并不总有更大增益。当前对照不能分离选深、读回、内容和硬件的独立贡献。', '',
'两模型的 LF 各有 70/76 条达到 1,024 枚上限，AH 为 44/80 和 47/80 条，RB 均为零。长文本结果限定于这段输出预算。', '')
emit('## 统计解释与题单例外','',
 '先累加同任务内的交付量与墙钟，再求速率。纯解码扣除首包，端到端包含预填充。三项等权综合仅作描述。以题配对重抽 50,000 次，RB 在各角色内抽题，LF 按 38 个主题整组抽样，AH 按题抽样。两阶段分别对两个模型乘三个任务的六项解码增益做 Bonferroni 校正，每项使用 99.167% 区间。端到端和综合仅给逐项 95% 区间。','',
 '两份 RB 留题消息在源文件中仅差一个前导空白，官方模板渲染后相同。原始预检因输入重复在计时前中止。新副本逐项核验两条的原消息摘要、所属阶段与角色、空白差异、渲染文本和编码，仅允许这对记录相同。保留原题单与两条计时，未替换任何题。初筛 118 条为 118 种输入，留题 236 条为 235 种输入，两阶段之间无重叠。','',
 '额外把 RB 两条相同渲染的记录当成一个抽样簇，保留各自原始权重，仅作相关性敏感性检查。','')
heading('模型/RB 留题原校正区间 %/两条绑定后 95% 区间（%）/两条绑定后校正区间 %')
for r in read('RB_cluster_sensitivity.csv'):
 row(r['model'],bound(H[r['model'],'RB','decode'],'lower_family','upper_family'),bound(r,'cluster_lo95','cluster_hi95'),bound(r,'cluster_lower_family','cluster_upper_family'))
emit('','每题每方法一次。区间没有纳入同题重复计时波动，模型绑定不同物理卡也会影响跨模型比较。每轮交付与每轮耗时的分解是实测关系，不能由 k=1 占比推断单一机制的因果贡献。','',
 '## 运行和复核','',
 f"有效批次自 {stages['start']} 至 {stages['end']}，历时 {stages['wall']}，含准备、资格、预热、生成与自动复核。阶段墙钟由两卡共享，包含阶段准备及等待。资格 24 条，初筛 708 条，留题 1,416 条。正式 708 组三法同题记录，1,416 条投机输出与同卡 AR 核对了完整 token、输入、长度和停止记录。每卡正式 1,062 条。", '',
 '服务器直接连接受阻后，从协调电脑获取锁定版本的 40 个公开源文件，核验清单后在私有机执行。前期网络连接受阻及模板重复输入拦截均发生在正式测速前。有效批次使用独立目录、原生 NEXTN、完整词表、FP32 GDN、完整 BF16 KV、ReplaySSM 32 槽、32 路 Split-KV、CUDA Graph、TP1、batch 1、非思考贪心、自然停止，上限 1,024。控制器为 single104，τ=0.40，K=15。SVIP 为 svip-tuned 的 speed8 配置。','')
heading('阶段/卡与模型/请求/阶段秒数/采样显存峰值 MiB/最高温度 °C/最高功率 W/高负载频率范围 MHz/中位 MHz/共卡采样/限功率采样/其他降频采样')
for v in runtime:
 row(v['stage'],v['gpu']+' · '+v['model'],v['requests'],f(v['stage_wall_s']),v['mem_peak_MiB'],v['max_C'],f(v['max_W']),v['min_MHz']+'–'+v['max_MHz'],v['median_MHz'],v['concurrent'],v['power_cap'],v['slowdown'])
emit('',f"常规遥测共 {tele['samples']} 个采样点，同卡多进程 {tele['multi_process_samples']} 次，遥测失败 {tele['failures']} 次。高负载指利用率至少 90%。限频原因另按约一分钟间隔采样。间隔采样可能遗漏短暂干扰。每阶段每模型各有一个 AR 引擎和一个投机引擎，12 份引擎日志中记录 {sum(int(x['exit_records']) for x in engines)} 次退出，其中 {sum(int(x['errors']) for x in engines)} 次非零。",'',
 '留题阶段 GPU 0 有 1 次高负载频率降到 2,505 MHz，按当时的回执时间定位在 9B AR，前后相邻采样均为 2,670 MHz。原因采样没有捕捉到限频标志，未发现持续降频或引擎重启。未排除任何样本。','',
 '从首次启动尝试至有效批次自动验收为 3 小时 18 分 32 秒。两次准备失败均未计入有效批次。服务器复验原始回执后，另在本地以脱敏计时复算 32 个吞吐比较、逐项区间及 12 个校正区间。','',
 '## 复算材料','',
 '- [原程序报告](share/REPORT.zh.md) 与 [原校验清单](share/SHA256SUMS)。',
 '- [脱敏计时](extra/timing.csv)、[运行汇总](extra/runtime.csv)、[退出记录](extra/engines.csv) 和 [独立复核](recheck.py)。',
 '- 在本目录使用含 NumPy 2.3.5 的 Python 执行下列两条命令。第二条的输出文件须尚不存在。原始生成内容、模型资产及服务器标识未打包。','',
 '```bash','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B recheck.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B review_intervals.py share strata.csv rb_check.csv','```')
(home/'实测复核.md').write_text('\n'.join(doc)+'\n')
