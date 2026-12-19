"""Render from the exported CSVs. Standard-library offline HTML."""
from tables import *
from html import escape
import re
def pick(xs,**kw):return next(x for x in xs if all(str(x[k])==str(v) for k,v in kw.items()))
def num(v):return float(v)
def f(v):return f'{float(v):.3f}'
def delta(a):return f'{100*(float(a)-1):+.3f}%'
def ci(x,p=''):return f"{delta(x[p+'ratio'])} [{delta(x[p+'lo'])}, {delta(x[p+'hi'])}]"
def md(data,names):
 v=[]
 for r in data:
  x={}
  for k in names:
   e=r.get(k)
   if e in (None,''):x[k]=None
   elif isinstance(e,str) and re.match(r'^-?\d+\.\d+(e[-+]?\d+)?$',e):x[k]=float(e)
   else:x[k]=e
  v.append(x)
 return table(v,names)
def page(t,name):
 (root/(name+'.md')).write_text(t)
 out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ling · P2.6 / P2.7</title><style>body{margin:4vw auto;max-width:1100px;padding:0 4vw 6vw;font:16px/1.8 system-ui;color:#1a3245}h1{font-size:2em}h2{color:#12695f;margin-top:2em;border-bottom:2px solid #bfd8d4}table{font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:.9em;width:100%}th,td{padding:.32em .7em;text-align:right;white-space:nowrap;border-bottom:1px solid #e0e7e5}th{background:#133c4a;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eef6f6}div{overflow:auto}img{width:100%}code{background:#ebf0f4;padding:0 .3em}p{overflow-wrap:anywhere}a{color:#12695f}</style><body>']
 grid=False
 for line in t.splitlines():
  if grid and not line.startswith('|'):out.append('</table></div>');grid=False
  if not line.strip():continue
  if line.startswith('|'):
   if line.startswith('|---'):continue
   kind='td' if grid else 'th'
   if not grid:out.append('<div><table>');grid=True
   out.append('<tr>'+''.join('<'+kind+'>'+escape(c.strip())+'</'+kind+'>' for c in line.strip('|').split('|'))+'</tr>');continue
  if line.startswith('!['):out.append('<img alt="chart" src="'+line.split('(')[1].split(')')[0]+'">');continue
  tag='h1' if line.startswith('# ') else 'h2' if line.startswith('## ') else 'p'
  s=escape(line.lstrip('# '));s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s);s=re.sub(r'\[([^\]]+)\]\(([A-Za-z0-9_.-]+)\)',r'<a href="\2">\1</a>',s)
  out.append(f'<{tag}>{s}</{tag}>')
 if grid:out.append('</table></div>')
 (root/(name+'.html')).write_text('\n'.join(out)+'</body></html>')
def early():
 w=read(root/'winner.json')
 a=load('T1_checks.csv');m=load('T2_components.csv');q=load('T2_paired.csv');z=pick(load('T2_increments.csv'),stage='all',s=0)
 lines=['# Ling-3.0-tiny · 草稿延伸与固定深度复验','普通 RTX 4090，TP1，单请求。使用上一轮 KDA 的空闲设备。SGLang 0.5.19、PyTorch 2.9.1+cu128、Triton 3.5.1。沿用 P2 确定性路径、BF16 权重及完整 KV、FP32 状态与逐轮合并。投机验证维持 16 路目标 MLA 和 32 槽 ReplaySSM。', '## 1　执行与数值核对',
 '本轮只改变提交后 MTP 延伸中的全历史 MLA。原分支在写入一次 KV 后进入确定性 Triton 单阶段统一 attention。新分支对同一前缀和当前块按 32 个历史位置交错分片，FP32 累计与合并，注意力乘值保持 BF16 乘法。草稿提议、主模型验证、提交和停止规则沿用原路径。',
 '采样来自 8K 与 32K 两档、低熵与高熵四格，每格每折先取顺序最前的一题，在历史 k=3 有效轮次的四分之一、四分之三附近回放。32 份快照均从真实前缀恢复。第 0 折用于选型，其余三折做工程复核。所有题均为曝光开发题。',
 '两道独立交叉核验样本覆盖 k=1 至 15，含首拒、中拒、全接受和替换拒绝后缀。页大小为 1。每轮物理行数 k+1，实际用于下一轮的行由接受前缀确定。32 槽逐轮合并，不存在跨多轮累积到第 32 槽的物理游标。旧实现没有单独返回 LSE，新路径用 FP32 稠密参考核验 LSE。绝对误差限和相对 L2 限来自旧版校准，见 [预注册文件](protocol.json)。',
 md([r for r in a if r['stage'] in ('cross','fit','check') and r['s']!='0'],dict(stage='阶段',s='路数',checks='比较数',full_scores='目标分数相同',same_top='下一枚相同',same_logits='草稿分数相同',max_abs='最大绝对误差',max_rel='最大相对 L2')),
 '上述计数按分支统计。cross 为宽度和拒绝核验，fit 为选型，check 为其余三折。目标分数逐位比较，同时以全词表 argmax 核查接受及补发。草稿分数存在浮点改变。同起点的候选链检查控制了本轮提案，不能说明自然生成每一轮的草稿串都相同。详见 [实际回放图](actual_graphs.csv) 和 [逐分支核验](micro_checks.csv)。',
 '## 2　同快照配对计时',
 f"旧版由 8K 到 32K 的整轮 GPU 时间平均增加 {f(z['whole_ms'])} ms，其中草稿 MLA 增加 {f(z['mla_ms'])} ms，占 {100*float(z['mla_share']):.3f}%。两档题集不同，分解说明了这批负载的时间去向。",
 md([r for r in m if r['stage']=='all'],dict(length='输入',s='路数，0 为旧版',points='每类测次',mla_ms='MLA',extend_ms='延伸',target_ms='验证',proposal_ms='提案',whole_ms='整轮 GPU',wall_ms='无探针整轮')),
 '单位为 ms/轮。每快照、每路径 k=3 各 21 次独立分项和 21 次无探针整轮。表内为算术平均。GPU 分项不能相加代替整轮墙钟。不同图的输出头等耗时也会不同，32 路在带事件图的输出头附近有额外开销。未分离的归一化和投影按合并段记录，见 [耗时拆分](T2_components.csv)。',
 f"按第 0 折的延伸配对比选出 {w['decision']} 路。每个快照先取 21 次比值的中位数，再按题和格等权几何平均。8、16、32 路相对旧版分别为 "+'、'.join(f(w['ratio'][str(s)]['extend']) for s in (8,16,32))+'。32 路扫描更快，整段延伸与无探针整轮的排序并不完全一致。没有根据后续跑分改选。',
 md([r for r in q if r['stage']=='check' and r['s']==str(w['new']) and r['metric'] in ('wall_ns','extend_ms')],dict(length='输入',metric='指标',prompts='复核题',ratio='新耗时 / 旧耗时',lo='下限',hi='上限')),
 '每档复核 6 题。区间按题分层重采样，样本很小。原始记录见 [微测](micro_raw.csv)。']
 return lines
if __name__=='__main__' and '--micro' in sys.argv:page('\n\n'.join(early()),'P26')
def full():
 lines=early()
 a=load('T4_natural.csv');pairs=load('T3_pairs.csv');c=load('T4_oof.csv');b=load('T6_bounds.csv');u=load('T7_oof.csv');t=load('T5_cost.csv');x=load('trigger.csv')
 win=[];keypairs=[]
 for length in ('8K','32K'):
  y=[r for r in a if r['length']==length and r['rep']=='both' and r['arm'].startswith('B')]
  best=max(y,key=lambda r:num(r['tok_s']));vs=pick(pairs,length=length,arm=best['arm'],ref='A1')
  win.append(f"{length} 自然生成事后最快的新固定深度为 k={int(best['arm'][1:])}，{f(best['tok_s'])} tok/s，相对 A1 {ci(vs,'decode_')}。折外重选后的增益为 {ci(pick(c,length=length,metric='tok_s',rule='fixed'),'decode_')}。")
  for arm,ref in [('B02','O02'),('B03','O03')]:
   r=pick(pairs,length=length,arm=arm,ref=ref)
   keypairs.append(dict(input=length,contrast=arm+'/'+ref,change=ci(r,'decode_'),e2e=ci(r,'e2e_'),wins=r['decode_win'],median=delta(r['decode_median']),p=r['decode_p'],holm=r['decode_holm']))
 lines+=['## 3　只改变草稿延伸的系统收益',
 '512 个正式请求已完成，32 题每题 8 配置各两遍。每一条的输出 token、自然终止或长度上限与同题普通解码对齐。A1 为真实单行解码，O 为原版，B 为 16 路，数字是每轮提议数。正式计时保留真实开销，分项、快照操作和预热独立。',
 md(keypairs,dict(input='输入',contrast='新 / 旧',change='纯解码变化 [95% 区间]',e2e='端到端变化 [95% 区间]',wins='解码胜题',median='逐题中位',p='原始 p',holm='校正 p')),
 '预先指定的主要比较是 32K 的 B03 / O03。胜题与逐题中位均在合并同一题的两遍后计算。按本次同题 AR 速度计算的每轮打平成本如下，负数表示已有余量。',
 md([r for r in load('T3_break_even.csv') if r['length'] in ('8K','32K') and r['rep']=='both'],dict(length='输入',arm='配置',to_A1_ms='解码需省 ms/轮',e2e_to_A1_ms='端到端需省 ms/轮')),
 '## 4　固定深度重选与普通解码',
 *win,
 md([r for r in a if r['length'] in ('8K','32K') and r['rep']=='both'],dict(length='输入',arm='配置',tok_s='解码 tok/s',e2e='端到端 tok/s',ttft_ms='首包 ms',ms_round='ms/轮',N='提交/轮',L='接受/轮',accept='接受比例',first_reject='首拒比例',EOS='EOS',cap='触顶',peak_GiB='峰值 GiB')),
 '![自然生成](natural.svg)',
 '解码速度为所有可测请求的首包后实际输出总数除以对应时间总和。端到端包含首包与预填充。每轮耗时由总解码时间除以轮数，逐轮 interval_ns 仅反映主机发起调用的时间，不能用作逐轮 GPU 耗时。显存为工作进程 PyTorch 分配高水位。四元组重复率为重复四元组数除以全部四元组数。',
 md([dict(length=r['length'],metric=r['metric'],policy=r['rule'],rate=r['rate'],change=ci(r,'decode_' if r['metric']=='tok_s' else 'e2e_')) for r in c],dict(length='输入',metric='选型目标',policy='折外规则',rate='折外 tok/s',change='相对 A1')),
 'fixed 用其余三折选择该长度最快的新固定深度。start 还允许按输入档回退到普通解码。各按自己的目标选择并合并第四折的实际计数。事后最快存在选择偏差。折内选择见 [选择记录](T4_folds.csv)，原始请求见 [自然生成](natural.csv)，四格和每遍见 [分组统计](T4_natural.csv)。',
 '## 5　新 B03 同前缀实测成本与接受',
 '全程八分位是主要分析。每题在实际轮起点上先取八个中点，再去重并排除参考剩余不超过 16 枚或尾轮裁剪的样本。固定偏移是独立的次要分析。两种取样有重叠，不合并成更多独立样本。每个起点完整恢复物理状态，轮换 15 档深度各三次。正式单轮墙钟不包含还原、切图、特征或 GPU 分项。',
 md([r for r in t if r['anchors']=='oct'],dict(length='输入',starts='有效起点',k='k',ms='墙钟 ms',L='接受/轮',N='提交/轮',first_reject='首拒率',accepted_all='全接收率',tok_s='局部 tok/s',not_nested='不嵌套',switch_us='切图 µs')),
 '![固定前缀](prefix.svg)',
 '回放的起点分布由 B03 决定。局部速度只能与相同起点上的策略比较。见 [起点与排除](anchor_plan.csv)、[严格样本](strict_branches.csv)、[逐深度标签](labels.csv) 和 [特征](features.csv)。',
 '## 6　事后选择的局部上限',
 md([dict(r,inc=ci(r)) for r in b],dict(length='输入',anchors='起点',max_k='上限',kind='选择粒度',starts='有效起点',keys='题数',tok_s='留一时钟',same_clock='同钟选评',inc='相对固定')),
 'oct 是全程八分位，offset 是固定偏移。固定、按题事后选和逐轮事后选均优化总提交 / 总时间。Dinkelbach 优化以独立二分复核，平局取小 k。留一时钟法使用两遍选动作，另一遍评分并轮换。相同前缀可在不同遍反复出现，事后动作需要知道真实接受结果，不能在线直接实现。',
 md(x,dict(length='输入',shallow='浅档最优 k',deep='深档最优 k',ratio='深 / 浅',trigger='触发补测')),
 '## 7　简单折外规则与额外决策预算']
 if (root/'extra_natural.csv').exists() and load('extra_natural.csv'):
  extra=load('extra_natural.csv');rows=[]
  for (l,m),v in sorted(by(extra,lambda r:(paneldata()[r['key']]['group'],r['arm'])).items()):
   rows.append(dict(l=l,m=m,count=len(v),tok=sum(float(r['decode_n']) for r in v)*1e9/sum(float(r['decode_ns']) for r in v)))
  lines[-1:-1]=['以下为触发的探索性自然补测，未并入主表。',md(rows,dict(l='档位',m='配置',count='条数',tok='解码 tok/s'))]
 lines+=['每个训练折内按长度选参数。once 在第一枚最大概率上做一次阈值判断，选短或长 k。stop 使用已经产生的第 1 至 3 枚最大概率，首次低于阈值便停止，最多 4 枚。只有短链嵌套时才进行规则推演。两项都不训练预测器。阈值扫描包含 0、0.1 至 0.9、0.95、0.99、0.999、0.9999 和 1。',
 md([dict(r,gain=ci(r),gain15=ci(r,'vs15_')) for r in u],dict(length='输入',anchors='起点',kind='策略',tok_s='折外 tok/s',gain='对固定≤4',gain15='对固定≤15',budget_us='预算 µs/轮',holm='对≤4 校正 p')),
 '额外时间预算按达到折外固定≤4的速度反推。负值意味着即使决策零开销也落后。切图是独立同步边界测量，含调度开销。实际特征抽取、回读、判断和额外图启动未并入在线路径，费用敏感性见 [开销表](T7_sensitivity.csv)。规则比较不等于在线收益。',
 '## 统计与适用范围',
 '以题为独立单位，长度和熵分层，整题各重复和各起点成组配对 bootstrap 10,000 次，种子 20261218。给出百分位 95% 区间，固定折外动作后重采样，不包括重选参数的不确定性。双侧 p 用居中的对数比 bootstrap 尾部比例加一修正，Holm 在两档主表的解码与端到端对照、自然折外对照、两类规则对两类固定深度的对照中分族校正。三位小数的 0.000 表示舍入，原值见 CSV。区间跨越零不能证明等效。每格 8 题，只支持该开发集的判断。',
 '本轮沿用原生 Ling MTP，未引入 GDN 预测头。现有证据没有证明跨模型特征与训练来源可直接迁移。未读取封存题，未运行 P3。详见 [独立核验](verification.json) 与 [运行版本](execution.json)。']
 advice=[]
 for length in ('8K','32K'):
  eligible=[r for r in u if r['kind'] in ('once','stop') and r['length']==length and r['anchors']=='oct']
  if eligible:
   r=max(eligible,key=lambda a:num(a['tok_s']))
   advice.append(f"{length} 上，两条简单规则中较高的为 {r['kind']}，相对≤4折外固定 {ci(r)}，相对≤15折外固定 {ci(r,'vs15_')}，前者允许额外 {f(r['budget_us'])} µs/轮。")
  else:advice.append(length+' 全程样本未通过短链可推导条件，不给出基于 k=15 置信度的策略结论。')
 lines+=['## 组件建议',*advice,'保留已核验的草稿延伸优化，按自然生成的折外结果决定固定深度。逐轮自适应仍需验证可见信号、决策开销和不同题上的稳定性，暂不作为已验证的部署收益。']
 page('\n\n'.join(lines),'REPORT')
if __name__=='__main__' and '--micro' not in sys.argv:full()
