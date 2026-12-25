import csv,html,math,json,hashlib
from pathlib import Path
p=Path('TAU_Sensitivity_Results')
def read(s):return list(csv.DictReader((p/'tables'/(s+'.csv')).open()))
def cols(s,keys):return {tuple(x[k] for k in keys.split()):x for x in read(s)}
r=cols('rates','model dataset arm')
e=cols('effects','model dataset arm metric')
a=cols('aggregate','model scope arm metric')
b=cols('best_observed','model scope metric')
jobs=list(csv.DictReader((p/'paired_times.csv').open()))
assert len(jobs)==len(set(x['job_id']for x in jobs))==960
assert all(all(x[f+'_ok']=='1' for f in ['input','output','policy']) for x in read('anchor_check'))
assert all(sum(x['gpu']==i for x in jobs)==480 for i in '01')
methods=['T'+str(i) for i in range(20,61,5)]
tasks={'MT':'MT-Bench','GSM':'GSM8K','HE':'HumanEval','8K':'SPEED 8K','32K':'SPEED 32K'}
models=['9B','4B']
def n(x):return format(float(x),'.3f')
def pct(x):return f'{float(x):+.3f}%'
def ch(x):return f'<span class="{"up" if float(x)>0 else "down" if float(x)<0 else ""}">{pct(x)}</span>'
def iv(v):return f"{ch(v['gain_vs_040_pct'])} <small>[{pct(v['lo95'])}, {pct(v['hi95'])}]</small>"
def table(head,body):
 return '<div class="tb"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr class="'+('ref' if line[0]=='0.40' else '')+'">'+''.join('<td>'+str(val)+'</td>'for val in line)+'</tr>'for line in body)+'</tbody></table></div>'
def f(arm):return 'AR' if arm=='AR' else '0.'+arm[1:]
def agg(m,arm,mode):return a[m,'four',arm,mode]
def display(m):return '两模型等权' if m=='both' else m
def chart(mode):
 vals=[float(agg(m,arm,mode)['gain_vs_040_pct']) for m in models for arm in methods]
 y0=math.floor(min(vals));y1=math.ceil(max(vals))
 x=lambda j:68+j*103
 y=lambda v:42+218*(y1-v)/(y1-y0)
 g=['<div class="chart"><svg viewBox="0 0 972 310" role="img" aria-label="两个模型的九档阈值相对零点四的综合吞吐变化">','<text x="14" y="18">相对 0.40 的四基准吞吐变化</text>']
 for i in range(y0,y1+1):
  g.append(f'<path stroke="{"#89a29f" if i==0 else "#e5eceb"}" d="M62 {y(i)}H924"/><text text-anchor="end" x="51" y="{y(i)+4}">{i}%</text>')
 for j,arm in enumerate(methods):
  g.append(f'<text text-anchor="middle" x="{x(j)}" y="285">{f(arm)}</text>')
 g.append(f'<path stroke="#809a9e" stroke-dasharray="4 5" d="M{x(4)} 32V265"/>')
 for mid,m in enumerate(models):
  color=['#00796b','#a75518'][mid]
  g.append(f'<circle fill="{color}" cx="{735+96*mid}" cy="13" r="5"/><text x="{747+96*mid}" y="18">{m}</text>')
  z=[float(agg(m,arm,mode)['gain_vs_040_pct']) for arm in methods]
  g.append('<polyline fill="none" stroke="'+color+'" stroke-width="2.6" points="'+' '.join(f'{x(j)},{y(v)}'for j,v in enumerate(z))+'"/>')
  for j,v in enumerate(z):
   g.append(f'<circle fill="{color}" stroke="white" cx="{x(j)}" cy="{y(v)}" r="4.6"><title>{m} · {f(methods[j])} · {pct(v)}</title></circle>')
 g.append('</svg></div>')
 return ''.join(g)
s=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen3.5 阈值敏感性实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f5;color:#142c38;font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1150px;margin:0 auto;padding:30px 38px 60px;background:white}h1{font-size:clamp(26px,4.5vw,40px);line-height:1.2;margin:12px 0 22px}h2{font-size:23px;border-top:1px solid #c6d7d7;padding-top:22px;margin:36px 0 10px}h3{font-size:19px;margin:25px 0 7px}.kicker{font-size:12px;letter-spacing:1.1px;color:#12655e;font-weight:700}.lead{background:#eef8f5;border-left:4px solid #00796b;padding:15px 20px;font-size:17px}.tb,.chart{overflow:auto;margin:12px 0 18px}table{border-spacing:0;width:100%;font-size:14px}td,th{padding:9px 11px;white-space:nowrap;text-align:right;border-bottom:1px solid #dae4e4}th{color:#365863;background:#f2f6f6;font-size:13px}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#f2f6f6}tr.ref td{background:#e6f5ef;font-weight:650}tbody tr:hover td{background:#f8f1e7}small{font-size:.89em;color:#536976;margin-left:3px}.up{color:#00786a}.down{color:#a34e1b}.chart svg{min-width:610px;width:100%;display:block}svg text{font-size:14px;fill:#3a5863}details{padding:10px 0}summary{color:#06675d;cursor:pointer;font-weight:650}input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;margin:8px 8px 0 0;padding:7px 20px;border-radius:6px;background:#e6eeee}input:checked+label{background:#0c454b;color:white}input:focus-visible+label{outline:2px solid #008c80}#dec:checked~.e2e,#end:checked~.decode{display:none}p{max-width:98ch}code{font-size:13px}li{margin:6px 0}@media(max-width:720px){main{padding:22px 15px}.tb table{font-size:13px}}@media print{body{font-size:10pt}main{padding:0}input,label{display:none}section{display:block!important}h2,h3{break-after:avoid}.tb{break-inside:avoid;overflow:visible}th,td{padding:4px;font-size:9px}svg{min-width:0!important}}
</style><main><div class="kicker">GDN　/　QWEN3.5　　·　　双 RTX 4090　　·　　2026 年 12 月 25 日</div>
<h1>统一使用 τ = 0.40 要付出多少吞吐？</h1>
<p class="lead"><b>建议先保留 0.40。</b> 相比各模型在本轮九档中观察到的解码峰值，9B 低 0.642%，4B 低 0.147%。按两个模型等权选择单一阈值，最高点为 0.45，0.40 低 0.361%。两模型在 SPEED 32K 上的最高点均为 0.40。</p>
<p>九档只改变未来位置的边际阈值。F1b 预测器、统一一步前瞻停止规则和控制器参数保持冻结。每题每法运行一次，保留自然 EOS。短任务上限 1,024 枚，长任务上限 4,096 枚。</p>
<input id="dec" name="view" type="radio" checked><label for="dec">纯解码</label><input id="end" name="view" type="radio"><label for="end">端到端</label>''']
for mode,label in [('decode','纯解码'),('e2e','端到端')]:
 s.append(f'<section class="{mode}"><h2>{label} · 四基准等权</h2>')
 s.append(chart(mode))
 summ=[]
 for m in [*models,'both']:
  z=b[m,'four',mode];summ.append([display(m),z['observed_best_tau'],pct(z['best_gain_vs_040_pct']),n(z['loss_040_vs_best_pct'])+'%',iv(agg(m,'T35',mode)),iv(agg(m,'T45',mode))])
 s.append(table(['模型','最高点','最高点增益','0.40 损失','0.35 相对 0.40 [95% 区间]','0.45 相对 0.40 [95% 区间]'],summ))
 s.append('<p>最高点增益以 0.40 的吞吐为分母；0.40 的损失以最高点为分母。两者分别计算。先对 SPEED 两档取几何平均，再与三个短基准等权。</p>'.replace('；','，'))
 s.append('<p>下表每格为每秒输出 token 数与相对同卡新 AR 的倍率。绝对速度由两卡总 token 数除以两卡总耗时得到。相对倍率先在卡内算，再对两卡取几何平均。最后一列为相对 0.40 的变化。</p>')
 for m in models:
  s.append(f'<h3>Qwen3.5-{m} · {label}</h3>')
  rows=[]
  for arm in ['AR']+methods:
   line=[f(arm)]
   for d in tasks:
    z=r[m,d,arm];line.append(n(z[mode+'_tps'])+' <small>'+n(z[mode+'_xAR'])+'×</small>')
   rows.append(line+['—' if arm=='AR' else ch(agg(m,arm,mode)['gain_vs_040_pct'])])
  s.append(table(['τ',*tasks.values(),'四基准'],rows))
  s.append(f'<details open><summary>{m} · 相邻阈值、分卡差异和删一题敏感性</summary>')
  rows=[]
  for d,name in tasks.items():
   for arm in ('T35','T45'):
    z=e[m,d,arm,mode]
    rows.append([name,z['tau'],iv(z),ch(z['gpu0_pct']),ch(z['gpu1_pct']),pct(z['delete_one_min_pct'])+' 至 '+pct(z['delete_one_max_pct']),' / '.join(z[k]for k in ['wins','losses','ties'])])
  s.append(table(['任务','τ','对 0.40 [95% 区间]','卡 0','卡 1','删一题变化范围','胜 / 负 / 平'],rows)+'</details>')
 s.append('</section>')
s.append('''<h2>为什么不同任务的最高点不同？</h2><p>提高 τ 会让继续提议的条件更严格。9B 在 GSM8K 上从 0.40 调到 0.45，每轮判断减少，轮耗时从 37.102 降到 35.660 毫秒，轮交付只从 5.543 降到 5.421 枚，解码净增 1.746%。在 SPEED 32K 上，轮耗时从 36.118 降到 35.395 毫秒，轮交付从 4.623 降到 4.520 枚，解码反降 0.221%。</p>
<p>4B 在 0.40 至 0.50 的四基准解码差距不到 0.150%。4B 的 0.45 在 SPEED 32K 上两卡方向相反，题目分配和计时波动都可能影响结果。两卡各自分题，没有为同题做两次独立复测。</p>
<p>下列明细仅涉及解码。k 是送验的草稿数，L 是首拒前连续接受数。轮交付包含目标补发并考虑末轮裁剪。等待时间已计入轮耗时。</p>''')
for m in models:
 for d,name in tasks.items():
  s.append('<details><summary>'+m+' · '+name+' 的九档决策明细</summary>')
  s.append(table(['τ','平均 k','平均 L','交付 / 轮','轮时 ms','判断 / 千枚','同步 ms / 千枚','补齐率','首枚 ms'],[[f(v)]+[n(r[m,d,v][k])+('%' if k=='one_more_pct' else '') for k in ['mean_k','mean_L','delivered_per_round','round_ms','decisions_per_1k_tokens','sync_ms_per_1k_tokens','one_more_pct','ttft_ms']]for v in methods])+'</details>')
s.append('''<h2>核验与统计口径</h2><ul>
<li>每卡 480 条，共 96 条普通贪心解码和 864 条投机请求。所有投机输出逐 token 匹配同卡同模型本批 AR。另有 280 条资格请求，均排除。每台投机引擎核对 252 个 FP32 阈值参数，8 个资格投机引擎各执行 18,630 项检查。</li>
<li>历史 T40 的输入、输出与决策计数摘要各匹配 96 / 96。未使用历史耗时。保持项目 SGLang 0.5.19、TP1、batch 1、BF16 完整 KV、FP32 GDN、32 槽 ReplaySSM、32 路 Split-KV、NEXTN 单链和 CUDA Graph。</li>
<li>每模型 40 个样本，48 个输入。MT-Bench 的两轮合并为一场，第二轮统一使用本批首轮 AR 输出。每任务 8 个题级样本。每卡分层、SPEED 再按熵分层，使用 PCG64(446) 共享抽样权重做 50,000 次配对重采样。SPEED 仅为已曝光开发题。</li>
<li>区间为逐项 95% 区间，无多重比较校正。最高点存在选优偏差。区间含零不能证明等价。证据支持保留统一阈值，但未证明 0.40 是全局最优。</li>
<li>短任务聚合审计原来把两个模型的 MT 第二轮请求总数写成 80。独立副本按 8 场 × 2 模型 × 10 方法重核 160 条。原始请求和引擎未改，恢复时跳过已完成的 640 条。正式请求没有删去失败或低速样本。</li>
<li>短、长两次主驱动运行至复算共约 1 小时 41 分钟，两阶段正式队列用时合计约 75 分钟。从首次启动至最终复算约 10 小时 45 分钟，含审计暂停与恢复间隔。北京时间 12 月 25 日 10:31 完成复算。</li></ul>
<p>在脱敏包的 TAU_Sensitivity_Results 目录下运行 <code>sha256sum --quiet -c CHECKSUMS.sha256</code> 和 <code>python3 -B recompute.py</code> 即可核验文件，并从计时数据重建五张统计表。原始 token 和服务日志仅保留在授权服务器。</p></main></html>''')
doc=''.join(s)
assert doc.count('<table>')==20 and '/Users/' not in doc and '/root/' not in doc
Path('TAU_Report.html').write_text(doc)
print('verified',len(jobs),len(doc),'20 tables')
