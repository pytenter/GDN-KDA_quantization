"""Regenerate Chinese tables from public summaries, with no model execution."""
from pathlib import Path
import csv,json,hashlib,sys
def run(p):
 def read(n):return json.loads((p/n).read_bytes())
 def rows(n):
  with (p/n).open() as f:return list(csv.DictReader(f))
 def fmt(x):
  if isinstance(x,float):return f'{x:.3f}'
  return str(x)
 def tab(head,rs):
  return '\n'.join('| '+' | '.join(map(fmt,r))+' |' for r in [head,['---']*len(head),*rs])
 def load(n,*columns):
  return {tuple(r[c] for c in columns):r for r in rows(n)}
 def dump(n,s):
  f=p/n;t=f.with_suffix('.temp');t.write_text(s+'\n');t.replace(f)
 def x(d,k):return float(d[k])
 def fields(d,cols):return [x(d,k) for k in cols.split()]
 def ci(d,v='95'):return f"[{x(d,'lo'+v):+.3f}, {x(d,'hi'+v):+.3f}]"
 v=read('verification.json');c=read('protocol.json');names=c['design']
 nat=load('T6.csv','card','band','method');pairs=load('T7.csv','card','band','metric','method','baseline')
 bands=['8K','32K']
 def ratio(card,m,r):return pairs[card,'both','decode',m,r]
 def meets(m,r):
  return x(ratio('A',m,r),'lo99375')>0 and x(ratio('B',m,r),'gain_pct')>0
 intro=[]
 for m in names:
  l=[m]
  for card in 'AB':
   l+= [x(nat[card,b,m],'decode_tok_s') for b in bands]
   l+= [x(ratio(card,m,'Native3'),'gain_pct') if m!='Native3' else 0.]
  intro.append(l)
 winners=[m for m in names[4:] if meets(m,'Native3')]
 final='、'.join(winners)+' 达到综合加速标准' if winners else '没有全深度方案达到综合加速标准'
 intra='D 同时胜过 B 和 C' if meets('D','B') and meets('D','C') else '未确认 D 同时胜过 B 和 C'
 cost='D 相对 D0 达到综合加速标准' if meets('D','D0') else '未确认显式判断费能带来额外提速'
 short='短链 Q23 达到标准' if meets('Q23','Native3') else '短链 Q23 未达到标准'
 lines=['# Ling-3.0-tiny R8 的全深度决策与自然生成',f"运行 {c['run']}，仅评估已曝光开发题。两卡各执行 864 次请求，题目为同一批 32 道。",'## T6　双卡首包后解码吞吐与相对 Native3 的综合收益',tab(['方法','A 8K','A 32K','A Δ%','B 8K','B 32K','B Δ%'],intro),f'{final}。{short}。{intra}。{cost}。','分档使用总交付量除以总解码时间，综合收益取两档速率比的几何平均后减 1。两卡独立计算。下表的区间单位为百分点。']
 comps=[]
 for m,r in c['primary']:
  u=ratio('A',m,r);w=ratio('B',m,r)
  sd=[x(pairs['A',b,'decode',m,r],'gain_pct') for b in bands]
  if meets(m,r):s='综合正向'
  elif x(u,'hi99375')<0 and x(w,'gain_pct')<0:s='综合负向'
  else:s='尚未确认'
  comps.append([m+'/'+r,*sd,x(u,'gain_pct'),ci(u),ci(u,'99375'),x(w,'gain_pct'),ci(w),s])
 lines+=['## T7　八项预登记对照',tab(['对照','A 8K %','A 32K %','A 综合 %','A 95%','A 99.375%','B 综合 %','B 95%','结论'],comps),
 '按长度、熵、折号分成 16 层，每层两题。整题配对有放回抽取 10,000 次，随机种子 446。每次抽样同步移动该题的三遍与全部方法，重算分档总量比及几何平均。主卡双侧 99.375% 区间下界高于零、复核卡同向且全部输出核对通过才认定有综合加速证据。某档退化时不推断两个长度都提速。T7.csv 另外列出端到端、分档及两卡全部区间和题级胜负。']
 lines+=['## T1　覆盖和正确性',
 f"外部 128 道训练题保留 5,756 个短起点。按题折外校准长样本 {v['calibration']} 个。主卡 31 题、246 个起点，3,690 个分段定价分支，{v['price_ns']:,} 次定价、{v['snapshot_ns']:,} 次在线与预定回放。复核卡比对 {v['gateB']} 个起点。两卡自然生成 {v['requests']:,} 次、{v['rounds']:,} 轮，均与 A1 的输出 token、长度与结束原因一致。同题同方法的六条决策轨迹中有差异的题组数为 {v['trajectory_variants']}。两张卡都有计算进程的监控区间约 {v['overlap_s']/60:.1f} 分钟。",
 '推理采用 SGLang 0.5.19，TP1、batch 1、FP32 KDA、ReplaySSM 32 槽、完整 BF16 KV、目标和草稿延伸各 16 路 Split-KV、CUDA Graph、NEXTN 单链 top-1、非思考贪心、seed 1、EOS 或 4,096 枚封顶。R8 是第 24 层草稿的训练递归深度。权重固定，训练 seed 446、β=0.8、学习率峰值 2e-5、256 更新。']
 if (p/'recovery.json').exists():
  fix=read('recovery.json')
  lines+=['### 数值核验拦截的首版问题','首次双卡检查发现 D0 动作不一致。当前 SGLang 确定性算子注册后，对一维向量 1 至 15 调用无维度 mean() 得到 120，正确结果为 8。35 维输入中只有平均熵这一项出现明显偏差。隔离决策图显式使用 sum()/15。使用初次冻结的参数对 246 个起点独立复验，D0 动作不一致从 100 个降为 0。保留原始长轨迹，重新测量全部定价和判断费、重新拟合、重新执行两卡检查。首版失败和作废计时不计入主表。见 recovery.json。']
 retr=read('overlap.json')['retry']
 lines+=[f'异常及重试共 {len(retr)} 次，详见 trials.csv。计时仅纳入校验成功的收据。', '## T2　第四枚连续命中与模型可达性']
 rr=[r for r in rows('T2.csv') if r['m']=='2' and r['j']=='4' and r['population'] in ('all','C3_at_2')]
 lines +=[tab(['长度','起点','n','真实 %','原预测 %','校准后 %','原 Brier','校准后 Brier'],[[r['band'],r['population'],r['n'],*[100*w for w in fields(r,'rate raw_mean cal_mean')],*fields(r,'raw_Brier cal_Brier')] for r in rr]),
 '旧 C3 第二次判断的第四枚预测上界为 41.076%，低于旧线性价格的 47.824% 和 44.846%。本轮 A/B/C/D/D0 都比较当前可达的全部 k 的累计效用。T2_reach.csv 记录验证面板上可选与到达深度，有限样本没选到的深度不能据此断言不可能。完整可靠性、AUROC 和缺失分母见 T2_all.csv。']
 if (p/'first_action.csv').exists():
  ev=rows('first_action.csv')
  for b in bands:
   z=[r for r in ev if r['band']==b];assert len(z)==4
   lines.append(f"{b} 只观察首枚时，面板上四连中预测最高 {100*max(x(r,'p4_max') for r in z):.3f}%，3→4 的逐折回本概率范围为 {100*min(x(r,'threshold') for r in z):.3f}% 至 {100*max(x(r,'threshold') for r in z):.3f}%。逐起点比较全部 4～15 与 1～3 枚，长链最大效用差为 {max(x(r,'max_long_adv') for r in z):+.4f} 个 token 等价值。10,001 个首枚置信度网格点的首判最大锁定深度为 {max(int(r['kmax_grid']) for r in z)}。D 首次继续观察的最佳净值为 {max(max(x(r,'gain1max'),x(r,'gain2max')) for r in z):+.4f}，不收判断费的 D0 在 {sum(int(r['D0check']) for r in z)}/{sum(int(r['n']) for r in z)} 个起点继续。")
 for r in rr:
  if r['population']=='C3_at_2':
   change=abs(x(r,'raw_mean')-x(r,'rate'))-abs(x(r,'cal_mean')-x(r,'rate'))
   lines.append(f"{r['band']} 旧 C3 到达第二判的固定子集上，平均预测与实际频率的绝对差缩小 {change*100:+.3f} 个百分点，负值表示差距扩大。")
 lines+=['## T3　每次判断的增量时间与价格','对同一状态配对，只增加一次目标判断。各位置先取三次差值中位数，再按题和训练折取中位数，保留有符号差。建模负费截为零。下表为各折所用费用和邻档耗时差的等权均值。']
 pr=rows('T3.csv');tmp=[]
 for b in bands:
  def mean(col,k):
   a=[x(r,col) for r in pr if r['band']==b and int(r['k'])==k]
   return sum(a)/len(a)
  tmp.append([b,*[mean(l,3) for l in ['first_us','b1_us','b2_us']],*[mean('delta_ms',k)*1000 for k in range(3,7)]])
 lines+=[tab(['长度','首判 μs','b=1 μs','b=2 μs','2→3 μs','3→4 μs','4→5 μs','5→6 μs'],tmp),
 '首判与之后的判断分开计费。每次判断只用一个锁页整数读回，不提前发射验证。两步跳跃中间无主机判断。全深度方案不采用短链专用的元数据预备路径。T3_judgment.csv 区分占位图与冻结后的实测。']
 lines+=['## T4　同前缀收益与控制开销','单位为 tok/s 或微秒/轮。旧固定图只作历史核对。定价图按实际 k 查本轮分段时钟，预定分段路径关闭判断，在线逐次实际决策。回本预算用预定路径与同期 Native3 计算。']
 budgets=load('T3_budget.csv','band','method','baseline')
 table4=rows('T4.csv')
 lines+=[tab(['长度','方法','定价图估计','预定分段','在线','控制 μs','打平预算','+1% 预算','在线 Δ%'],[[r['band'],r['method'],*fields(r,'segmented_pricing_gross preset_tok_s online_tok_s extra_us'),*fields(budgets[r['band'],r['method'],'Native3'],'break_even_us plus1_us'),x(r,'vs_native')] for r in table4])]
 lines+=[tab(['长度','分段图深度','事后 tok/s','相对分段 3 %'],[[r['band'],r['range'],*fields(r,'tok_s vs_segmented3')] for r in rows('T4_oracle.csv')]),'事后上界优化总交付量除以总时间，分式迭代与二分互核。它知道每个位置的实际接受与耗时。','## T5　主卡自然轨迹及重判间隔']
 lines+=[tab(['长度','方法','平均 k','k≥4 %','读回/轮','CHECK1','CHECK2','提前锁定 %','验证轮','提交/轮','端到端 tok/s'],[[b,m,*fields(nat['A',b,m],'mean_k p4plus reads_per_round'),nat['A',b,m]['b1'],nat['A',b,m]['b2'],*fields(nat['A',b,m],'early_locked_pct'),nat['A',b,m]['rounds'],*fields(nat['A',b,m],'delivered_per_round e2e_tok_s')] for b in bands for m in names])]
 lines+=['B、C 独立拟合，分别只准继续 1 或 2 枚。D 可动态选择，D0 拟合时忽略额外判断费。T5_cpu.csv 中关闭校准与固定 D 参数屏蔽间隔仅为 CPU 解释性估计。','## T8　决策建议与限制']
 for b in bands:
  d=nat['A',b,'D'];u=nat['A',b,'Native3'];v4=next(r for r in table4 if r['band']==b and r['method']=='D')
  used=[str(k) for k in range(1,16) if int(d['k'+str(k)])]
  lines.append(f"{b} 主卡 D 实际深度 {', '.join(used)}，同前缀预定相对 Native3 为 {x(v4,'preset_vs_native'):+.3f}%，在线为 {x(v4,'vs_native'):+.3f}%，在线额外控制耗时 {x(v4,'extra_us'):.3f} μs/轮。自然生成相对 Native3 增减 {int(d['rounds'])-int(u['rounds']):+} 轮，每轮墙钟增减 {x(d,'ms_per_round')-x(u,'ms_per_round'):+.3f} ms。")
 lines +=[final+'。'+intra+'。'+cost+'。',
 '建议'+('保留 Native3 作为部署默认。' if not winners and not meets('Q23','Native3') else '只将达到标准的方案带入独立验证，分档退化场景保留 Native3。')+'结果仅适用于这 32 道已曝光的开发题，区间不含重新拟合的全部不确定性。未评估独立留出题。']
 dump('REPORT.md','\n\n'.join(lines))
 dump('T8.md','\n\n'.join(lines[-4:]))
 dump('README.md',f"# {c['run']}\n\n[报告](REPORT.md) · [核验](verification.json) · [协议](protocol.json) · [执行说明](../../deployment_variants/20261221/{c['run']}/README.md)\n\n原始脱敏时钟见 price_ns.csv、snapshot_ns.csv 和 requests.csv。决策序列见 rounds.csv.gz，以 seq 关联逐题记录。")
 dump('CHECKSUMS.sha256','\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in sorted(p.iterdir()) if f.is_file() and f.name!='CHECKSUMS.sha256'))
if __name__=='__main__':run(Path(sys.argv[1]))
