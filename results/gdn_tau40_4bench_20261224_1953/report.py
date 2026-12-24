"""Generate the Chinese tables and interpretation from verified non-private rows."""
import csv,json,sys,datetime,math,collections
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_bytes())
def rows(file):
 with (root/file).open() as f:return list(csv.DictReader(f))
def load(name,keys):
 return {tuple(x[k]for k in keys.split()):x for x in rows('tables/'+name+'.csv')}
r=load('rates','model dataset arm');e=load('effects','model dataset metric effect');g=load('aggregate','model scope metric effect')
tasks=dict(MT='MT-Bench',GSM='GSM8K',HE='HumanEval',**{'8K':'SPEED 8K','32K':'SPEED 32K'})
ms=['9B','4B'];arms=['AR','FULL40','STATIC40','NOLOCK40','NOEXT40']
a=['prediction','stopping','lock_given_no_extension','extension_given_lock']
n=['动态预测','统一停止','已有关闭补齐前提下的锁定','已有锁定前提下的补齐']
def num(x,k):return float(x[k])
def fmt(x,s='+.3f'):return format(float(x),s)
def eff(x,primary=False):
 lo,hi=('lo_family','hi_family') if primary else ('lo95','hi95')
 return fmt(x['gain_pct'])+' ['+fmt(x[lo])+', '+fmt(x[hi])+']'
def tbl(cols,lines):
 return ['|'+'|'.join(cols)+'|','|---|'+'---:|'*(len(cols)-1)]+['|'+'|'.join(z)+'|'for z in lines]+['']
def dur(s):
 h,r=divmod(round(s),3600);m,t=divmod(r,60);return f'{h} 小时 {m} 分 {t} 秒'
q=read('timeline.json');allrows=[];ops=[];cfg=[];hist=[]
for sc in ['short','speed']:
 ops+=read(sc+'/events.json'); cfg.append(read(sc+'/config.json'))
 allrows.extend(rows(sc+'/gpu0.csv')+rows(sc+'/gpu1.csv'))
 hist+=list(read(sc+'/checks/qualification.json').values())
assert len(allrows)==4160 and len({x['job_id'] for x in allrows})==4160 and all(x['ids_equal']=='1'for x in allrows)
assert read('DONE.json')['verified']
start=datetime.datetime.fromisoformat(q['start_driver_or_staging_utc'])
dates={tuple(x.split()[1:]):datetime.datetime.fromisoformat(x.split()[0]) for x in q['phases']}
elapsed=(dates['both','COMPLETE']-start).total_seconds()
formal=sum((dates[s,'VERIFYING']-dates[s,'RUNNING']).total_seconds() for s in ('short','speed'))
retry=[x for x in ops if x.get('rc') or x.get('resume')]
ll=['# Qwen3.5 双卡 TAU40 组件消融','','## 核验范围','',f'合计 4,160 条正式请求，每卡 2,080 条。832 条 AR 全部本轮新生成。3,328 条投机输出逐 token、长度、终止和输入历史与同卡新 AR 一致。两阶段单列资格请求 {sum(x["req"] for x in hist)} 条。调度和核验共用时 {dur(elapsed)}，其中两个正式阶段合计 {dur(formal)}，含各自启动及准备。引擎非零退出或断点续跑事件 {len(retry)} 条。','',
'同一模型、同一卡、同一任务先合并全部请求，再对两卡的吞吐比取等权几何平均。绝对吞吐为总输出量除以两卡请求耗时之和。纯解码去掉首包及其时间，端到端包含预填充。每个请求测一遍，置信区间衡量题间抽样不确定性，不能量化同题重测波动。MT-Bench 将两轮合为一场对话，使用第一轮同卡 AR 输出构造第二轮。SPEED 8K 与 32K 各 16 题均为已曝光开发题。其他三项也是复用原 P2 题单。结果仅反映此批吞吐，不评价答案质量。','',
'所有组使用同一目标模型版本与 BF16 权重，FP32 GDN，32 槽 ReplaySSM，完整 BF16 KV，单卡 TP1、batch 1。普通解码为 aligned2。投机组使用原生 NEXTN 单链 top-1、目标和延伸各 32 路分组 Split-KV、CUDA Graph。非思考贪心，seed 1，短任务上限 1,024 枚，长任务 4,096 枚，正常 EOS。四组均原价承担预测和同步开销，STATIC40 在预测计算后用冻结曲线覆盖，实际固定 5 枚。它不能代表原生 Fixed-5 或最优固定深度。','',
'主表速度单位为 tok/s，括号内为相对同卡 AR 的倍率。动态预测一列为 FULL40 相对 STATIC40，统一停止一列为 FULL40 相对 NOLOCK40。增益和区间单位均为百分比。按卡和任务分层，MT 再分对话类别，SPEED 再分熵。使用 PCG64(446) 做 50,000 次题级配对重采样，模型和方法共用重采样权重。两列主效应采用 20 项 Bonferroni 同时区间。','']
for m in ms:
 ll+=['## Qwen3.5-'+m,'']
 def tps(z):return f"{float(z['decode_tps']):.3f} ({float(z['decode_xAR']):.3f}×)"
 ll+=tbl(['任务','AR','FULL40','STATIC40','NOLOCK40','动态预测增益','统一停止增益'],[[tasks[d]]+[tps(r[m,d,b])for b in arms[:4]]+[eff(e[m,d,'decode',j],True)for j in a[:2]]for d in tasks])
 for j,label in zip(a[:2],n[:2]):
  signs=collections.defaultdict(list)
  for d in tasks:
   x=e[m,d,'decode',j];key=0 if float(x['lo_family'])>0 else 1 if float(x['hi_family'])<0 else 2
   signs[key].append(tasks[d])
  if len(signs[0])==len(tasks):
   weakest=min(tasks,key=lambda d:float(e[m,d,'decode',j]['gain_pct']))
   x=e[m,weakest,'decode',j]
   ll+=[f"{label}在五档任务上的同时区间均高于零。点估计最小的是 {tasks[weakest]}，该档有 {x['wins']} 个样本加速、{x['losses']} 个样本减速。",'']
  else:ll+=[str(dict(signs)),'']
ll+=['## 统一停止的两个动作','','NOEXT40 只做提前锁定。第一项为 NOEXT40 相对 NOLOCK40，第二项为 FULL40 相对 NOEXT40，均列逐项 95% 区间。这是嵌套对照，两个百分比不能相加，也不能解释成完整二因素交互。','']
ll+=tbl(['模型','任务','NOEXT40 tok/s','关闭补齐时的锁定增益','已有锁定时的补齐增益'],[[m,tasks[d],tps(r[m,d,arms[4]])]+[eff(e[m,d,'decode',j])for j in a[2:]]for m in ms for d in tasks])
ll+=['## 任务等权汇总','','三项短任务各占三分之一。SPEED 开发集两档等权。四基准先将 SPEED 合成一个基准，四项各占四分之一。均按倍率几何平均，逐项 95% 区间只作补充。','']
ll+=tbl(['模型','范围','动态预测解码','统一停止解码','动态预测端到端','统一停止端到端'],[[m,label]+[eff(g[m,z,h,j])for h in ('decode','e2e')for j in a[:2]]for m in ms for z,label in [('short3','三项短任务'),('speed_dev','SPEED 开发集'),('four_descriptive','四基准描述值')]])
ll+=['## 含预填充的端到端结果','','速度为总输出 token 除以总请求秒数，组件增益仍按卡配对，区间为逐项 95%。','']
ll+=tbl(['模型','任务','AR','FULL40','STATIC40','NOLOCK40','NOEXT40','动态预测 %','统一停止 %'],[[m,tasks[d]]+[fmt(r[m,d,b]['e2e_tps'],'.3f')for b in arms]+[eff(e[m,d,'e2e',j])for j in a[:2]]for m in ms for d in tasks])
ll+=['## 动作与时间' ,'','平均 L 计连续接受的草稿，交付另含目标补发并按实际停止裁剪。每轮毫秒用首包后的整段解码时间除以发出输出的验证轮数。读回为每千枚实际解码 token 的动作判断数。','']
ll+=tbl(['模型','任务','组','端到端 tok/s','首包 ms','平均 k','平均 L','交付/轮','ms/轮','判断/千枚','补齐 %'],[[m,tasks[d],b]+[fmt(r[m,d,b][k],'.3f') if r[m,d,b][k] else '—' for k in ('e2e_tps','ttft_ms','mean_k','mean_L','delivered_per_round','round_ms','decisions_per_1k_tokens','extension_pct')]for m in ms for d in tasks for b in arms])
ll+=['## 运行与异常','','北京时间 2026 年 12 月 24 日 19:54:24 启动，23:02:02 生成 DONE 标记。23:03:11 完成服务器二次复算。两卡共 185 次同步温度采样，GPU 0 和 GPU 1 各自的最高采样值为 65°C 和 62°C。未记录 OOM、抢占、输出分叉或失败重试。日志中出现多模态处理器缺少 numba 的可选导入提示。本轮使用文本输入，逐请求图及数值核验通过，未发现相应的解码路径回退。','',
'按同卡 AR 输入去重，短任务 9B 有 32/384 条、4B 有 31/384 条触及上限。长任务分别有 8/32 条和 13/32 条触顶。以上请求全部计入，四个投机组的长度和停止原因与 AR 一致。短任务中 768 条 AR 的输入摘要、长度和卡分配与既有题单一致，MT-Bench 第二轮用本次第一轮实际输出构造。','',
'独立核查 781,056 个流式包及 380,242 个投机轮次。四张 CSV 合计 778 行，两套复算记录见 [本地](independent.txt) 和 [服务器](server_independent.txt)。使用基准提交 73d2a32 的 14 份固定上游材料。9B 清单记录 revision c202236235762e1c871ad0ccb60c8ee5ba337b9a。4B 清单只标模型名，核验依据为权重文件、模板和控制器的摘要。','']
ll+=['## 核验材料' ,'','每阶段的 config.json、instrumentation.json、events.json 和 checks/qualification.json 保存硬件类型、执行路径与核验结果。逐请求收据位于两阶段的 gpu0.csv 和 gpu1.csv，脱敏流式记录与动作位于各自 public 目录。逐卡倍率、逐项与同时区间见 tables/effects.csv。完整深度分布见 tables/depth.csv。','']
assert all(float(e[m,d,'decode',z]['lo_family'])>0 for m in ms for d in tasks for z in a[:2])
ll[2:2]=['## 结论与组件建议','','**建议同时保留 F1b 动态预测与统一停止。** 两个模型、五档任务的 20 项解码主对照都支持改善，两个物理卡上的点估计方向也一致。四基准描述性等权汇总中，9B 的动态预测和统一停止分别贡献 +12.209% 和 +2.550%，4B 分别贡献 +12.233% 和 +5.328%。两项使用不同分母，不能相加。','',
'**动态预测的价值在于分配草稿。** 9B 在 MT-Bench 将平均草稿深度从 5.000 缩短至 3.836，每轮交付仍由 3.284 变为 3.292，轮时从 32.791 ms 降到 29.509 ms。在 HumanEval 则把平均深度增至 7.521，轮时从 32.765 ms 增至 38.927 ms，但每轮交付从 4.924 增到 6.684，足以抵消耗时。32K 平均深度只有 4.905，接近静态的 5.000，每轮交付仍由 3.812 增至 4.350。','',
'**统一停止对 4B 更有帮助。** 例如 4B 的 MT-Bench 相对 NOLOCK40，每千枚判断从 1,004.676 降至 836.885，平均轮时从 17.511 ms 降至 16.985 ms，每轮交付从 3.085 增至 3.200。两项共同改善。9B 的 HumanEval 中，完整方法相对 NOLOCK40 仍有 39/128 题较慢。单独考察已经锁定后再补一枚，9B HumanEval 的解码增益为 '+eff(e['9B','HE','decode',a[3]])+'%，端到端仅 '+eff(e['9B','HE','e2e',a[3]])+'%，端到端区间跨零。不能据此保证每题或每个内部动作都有端到端收益。','']
(root/'REPORT.md').write_text('\n'.join(ll))
