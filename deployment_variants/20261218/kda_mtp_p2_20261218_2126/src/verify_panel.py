"""Second analysis from the exported observations. No solver or data from the fitted policy."""
import csv,sys,math,json,statistics,collections
from pathlib import Path
root=Path(sys.argv[1]).resolve()
def data(f):
 with (root/(f+'.csv')).open() as fd:return list(csv.DictReader(fd))
def close(a,b):
 assert math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-12),(a,b)
def ratio(rows,n='decode_n',t='decode_ns'):
 return sum(int(a[n]) for a in rows)*1e9/sum(int(a[t]) for a in rows)
obs=data('natural')
index={(x['key'],x['repeat'],x['method']):x for x in obs}
assert len(index)==len(obs)==1152
for (p,r,m),x in index.items():
 y=index[p,r,'A1']
 assert x['input_sha']==y['input_sha']
 assert int(x['n'])-int(x['first_n'])==int(x['decode_n'])
 assert int(x['total_ns'])-int(x['ttft_ns'])==int(x['decode_ns'])
 if m.startswith('B'):
  assert int(x['rows'])==int(m[1:])+1
  assert all(x[a]==y[a]==index[p,'1','A1'][a] for a in ('output_sha','n','end'))
for x in data('T3'):
 rows=[r for r in obs if x['method']==r['method'] and x['cell'] in ('all',r['cell'])]
 close(ratio(rows),x['tok_s']);close(ratio(rows,'n','total_ns'),x['e2e'])
actions={(r['cell'],r['key'],r['anchor']):r for r in data('oracle_actions') if r['view']=='strict'}
out={}
src=data('strict_branches')
assert len(src)==10035
for cell in ['all','8K-low','8K-high','32K-low','32K-high']:
 raw=[r for r in src if cell in ('all',r['cell'])]
 keys=sorted(set((x['key'],x['anchor']) for x in raw))
 assert len(set((x['key'],x['anchor'],x['k'],x['repeat']) for x in raw))==len(keys)*45==len(raw)
 scores={}
 for mode in ['3','fixed','prompt','round']:
  def group(p,a):
   return (p,a) if mode=='round' else p if mode=='prompt' else 'fixed'
  matrix=collections.defaultdict(lambda:collections.defaultdict(lambda:[[0,0] for _ in range(3)]))
  for x in raw:
   v=matrix[group(x['key'],x['anchor'])][int(x['k'])][int(x['repeat'])-1]
   v[0]+=int(x['N']);v[1]+=int(x['wall_ns'])
  def choose(h):
   z={g:[(k,sum(a for j,(a,t) in enumerate(v) if j!=h),sum(t for j,(a,t) in enumerate(v) if j!=h)) for k,v in ks.items() if mode!='3' or k==3] for g,ks in matrix.items()}
   lo,hi=0.,1e6
   for _ in range(65):
    mid=(lo+hi)/2
    if sum(max(a*1e9-mid*t for k,a,t in vals) for vals in z.values())>0:lo=mid
    else:hi=mid
   return {g:max(vals,key=lambda v:(v[1]*1e9-v[2]*lo,-v[0]))[0] for g,vals in z.items()}
  pick=choose(-1)
  assert all(int(actions[cell,p,a][mode])==pick[group(p,a)] for p,a in keys)
  N=T=H=U=changed=0
  for h in range(3):
   val=choose(h)
   for g,k in pick.items():
    a,t=matrix[g][k][h];N+=a;T+=t
    a,t=matrix[g][val[g]][h];H+=a;U+=t;changed+=int(k!=val[g])
  main=next(r for r in data('T5') if r['cell']==cell and r['view']=='strict' and r['action']==mode)
  close(N*1e9/T,main['tok_s']);close(H*1e9/U,main['held_tok_s'])
  scores[mode]=dict(choices=len(pick),held_choice_changes=changed,committed=N,ns=T,speed=N*1e9/T,held=H*1e9/U)
 out[cell]=scores
summary={'checked_rows':len(obs),'checked_replay_rows':len(src),'strict':out}
(root/'independent_check.json').write_text(json.dumps(summary,indent=2)+'\n')
print('PASS',len(obs),len(src),out['all'])
def stat(c,m,condition=None):
 rows=[o for o in obs if o['method']==m and o['cell'].startswith(c) and (condition is None or o['end']==condition)]
 return ratio(rows),ratio(rows,'n','total_ns'),sum(int(o['n'])-1 for o in rows)/sum(int(o['rounds']) for o in rows)
lines=['# Ling-3.0-tiny 的 MTP 深度选择与自适应空间','',
'单张普通 RTX 4090，SGLang 0.5.19，FP32 KDA，TP1，batch 1，完整历史，贪心解码。下表来自 32 道已曝光开发题，每格 8 道，每道两遍。每轮提出 k 枚，再由目标验证 k+1 个位置。无新训练或在线控制器。','',
'## 自然生成实测','',
'| 提示 | 同口径普通解码 | k=2 | k=3 | 最佳固定 k | 相对普通解码 | 95% 配对区间 | 最佳档较快题数 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for c in ['8K-low','8K-high','32K-low','32K-high']:
 win=max(range(1,16),key=lambda i:stat(c,f'B{i:02}')[0])
 ref=stat(c,'A1')[0];b=stat(c,f'B{win:02}')[0]
 z=next(q for q in data('T3_paired') if q['cell']==c and q['method']==f'B{win:02}' and q['ref']=='A1')
 lines.append(f"| {c} | {ref:.3f} | {stat(c,'B02')[0]:.3f} | {stat(c,'B03')[0]:.3f} | {win} | {100*(b/ref-1):+.3f}% | {100*(float(z['lo'])-1):+.3f}% 到 {100*(float(z['hi'])-1):+.3f}% | {z['faster']}/8 |")
lines+=['','吞吐单位为 tok/s。各档先汇总首包之后的实际交付量与耗时，再相除。区间按题配对重采样 10,000 次，种子 20261218，重复随题一起抽样。表中最佳档依照本批结果选择，区间未校正选档偏差。四折留题外选档在四组都复现相应选择。','']
for c,m in [('8K','B02'),('32K','B03'),('','B03')]:
 a,e,_=stat(c,'A1');b,t,n=stat(c,m)
 lines.append(f"- {c or '全部'}，{m} 对 A1。解码 {a:.3f} → {b:.3f} tok/s（{(b/a-1)*100:+.3f}%），含预填充 {e:.3f} → {t:.3f} tok/s（{(t/e-1)*100:+.3f}%），平均提交 {n:.3f} 枚/轮。")
lines+=['','8K 低熵时，k=2 约 12.732 ms 提交 2.665 枚。32K 低熵时，k=3 约 21.028 ms 提交 3.001 枚，每枚约 7.007 ms，已经超过普通解码的 6.705 ms。32K 高熵投机与普通解码的配对区间跨越零。','',
'合并以后 k=3 仅领先 k=2 约 0.023%，优势小于抽样波动。固定 A1 输出后有 15 题自然 EOS、17 题达到 4,096 上限，平均四元组重复率为 54.339%。保留所有题，以下按结束方式做敏感性分析。','']
for condition,name in [('stop','自然 EOS'),('length','触顶')]:
 a,e,_=stat('','A1',condition);b,t,_=stat('','B03',condition)
 lines.append(f"- {name}，k=3 相对 A1 的解码吞吐变化 {(b/a-1)*100:+.3f}%，含预填充变化 {(t/e-1)*100:+.3f}%。")
lines+=['','## 数值验收与后端归因','',
'统一数值后的 A1 是真实单位置解码。k=1–15 的 960 条 Replay 请求逐 token、长度、停止原因都对齐 A1。额外固定与混合深度资格检查 86/86 通过。同快照统一计算后 210/210 共享目标 logits 相同。相同进度的 202 次状态比较中，递归状态、卷积和目标及草稿有效 KV 一致，但有 90 次下一步草稿所用隐藏量存在差异，最大绝对差 0.03125，下一枚 top-1 全相同。不能推广为所有中间值按位相同。','',
'原版目标在验证宽度从 8 到 9 时切换 MoE 路由计算方式，在第 2 层首次观察到差异。统一版还同时固定投影、LM head 与 MLA 归约。A1 与原版普通解码 A0 仅 9/32 题全文一致。因此验收只对 A1 的数值定义成立。','',
'原生 NEXTN 为 52.480 tok/s，与 A1 相同的只有 14/64 条。统一版 Replay k=3 为 171.212 tok/s。两条路径的算术、注意力实现与输出同时改变，不能用 3.262 倍估计状态后端收益。另行控制算术、同输出的 5 题 × 2 遍、128 token 上限短诊断，快照 153.608 → Replay 157.611 tok/s（+2.606%）。该小样本分块运行，无法确定全长请求的独立贡献。','',
'## 同前缀事后上限','',
'32 题重建得到 224 个可执行起点。1 个起点只剩 16 枚，按预定规则单列。其余 31 题 223 起点 × 15 深度 × 3 遍，合计 10,035 条严格配对。另有 2,790 条分项测量，未与自然吞吐混合。','',
'| 选择方式 | tok/s | 相对最佳固定 | 相对逐题选择 | 两遍选档、第三遍评分 tok/s |',
'|---|---:|---:|---:|---:|']
g=out['all']
for m,n in [('3','固定 3'),('fixed','最佳固定 2'),('prompt','每题事后选一次'),('round','每轮事后选一次')]:
 v=g[m]['speed']
 lines.append(f"| {n} | {v:.3f} | {100*(v/g['fixed']['speed']-1):+.3f}% | {100*(v/g['prompt']['speed']-1):+.3f}% | {g[m]['held']:.3f} |")
lines+=['','独立复算用二分法求使各组最优的 Σ(N−ρT) 为零的 ρ。逐一核对原迭代解的动作和三次轮换评分。合并样本中每次用两遍时钟选择的动作都和三遍选择相同，所以表中留一遍结果相同。选动作仍看到了实际交付量。29/31 题内部发生深度反转。全部 223 个位置中 217 个选择 k≤4。这里只覆盖 B03 轨迹的采样点，无法预测改变深度后访问的新位置。','',
'## 下一步的组件取舍','',
'| 追加草稿 | 平均多耗时 ms | 多交付的起点 | 抵扣时间成本后的平均净 token |',
'|---|---:|---:|---:|']
for k in range(1,6):
 v=[x for x in data('extra_observations') if int(x['m'])==k]
 lines.append(f"| {k} → {k+1} | {statistics.mean(float(x['delta_ms']) for x in v):.3f} | {sum(int(x['delta_N'])>0 for x in v)}/{len(v)} | {statistics.mean(float(x['net_tokens']) for x in v):+.3f} |")
lines+=['','1. 优先测未来接受预测。第 2 枚在 118/223 个起点能增加交付，第 3 枚只有 57/223，第 4 枚只有 23/223。先看能否提前区分该停在 1–2 枚、还是值得猜到 3–4 枚。现有结果没有验证预测器能学到多少。','2. 成本模型先保留线性基准和逐深度查表。四组各四折，留出折整轮平均曲线 RMSE 的均值如下。']
for name,method in [('线性','linear'),('分段线性','segmented'),('实测查表','table')]:
 v=[x for x in data('T4_fits') if x['method']==method and x['cost']=='wall' and x['split']!='all']
 lines.append(f"   - {name}为 {statistics.mean(float(x['rmse']) for x in v):.3f} ms，给定真实平均交付量时选中最佳档 {sum(x['predicted_best']==x['actual_best'] for x in v)}/{len(v)} 次。")
lines+=['3. 暂不默认追加一枚。表中时间价格由同组其他题的最佳固定吞吐确定。相邻档比较不等于控制器停止点上的实测，是否保留有条件追加仍需单独消融。','',
'## 复核与限制','',
'5 次早期环境和诊断异常保留在 T7_attempts.csv，涉及空对象、Triton 共享内存、列表与数组拼接以及两次非有限诊断值序列化。正式请求无缺项。T4 中目标验证仅有整段 GPU 时间，无法据此将变化归于单个 KDA 或 MLA 算子。设备采样在服务器首次导出后又增加两行。两地复算的时间、提交量、最优档和动作一致，查表在训练集上接近零的残差可因浮点末位改变最大误差所在的 k，不用于选档。','',
'详细表格和图见 [REPORT.md](REPORT.md)。请从仓库根目录执行以下命令，在新目录重新生成结果。依赖和校验方法见 [部署说明](../../deployment_variants/20261218/kda_mtp_p2_20261218_2126/README.md)。','','```bash','bash deployment_variants/20261218/kda_mtp_p2_20261218_2126/reproduce.sh','```','']
(root/'SUMMARY.md').write_text('\n'.join(lines))
