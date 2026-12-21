"""Regenerate diagnostics solely from privacy-filtered CSV files."""
from summarize7 import *
import hashlib
from summarize_gpu import aggregate
def tab(cols,data):
 fmt=lambda x:f'{x:.3f}' if type(x)==float else str(x)
 return '\n'.join('| '+' | '.join(map(fmt,r))+' |' for r in [cols,['---']*len(cols),*data])
def work(p):
 run(p)
 q=read(p/'refits.csv')
 assert len(q)==40 and len(set((r['fold'],r['variant']) for r in q))==40
 by={(r['fold'],r['variant']):r['model'] for r in q}
 assert all(by[f,'0']==by[f,'D0'] for f in '0123')
 paths=read(p/'paths.csv');single=read(p/'single_paths.csv')
 def index(w):return {(r['key'],r['anchor'],r['variant']):r for r in w}
 pairs=index(paths);one=index(single)
 assert len(pairs)==2460 and len(one)==738
 for k,a,s in pairs:
  x=pairs[k,a,s]
  if s=='D0':assert x['path']==pairs[k,a,'0']['path']
  if s=='D':assert one[k,a,'S1']['k']==x['k']
  actions=json.loads(x['path']);m=1
  for i,v,op,b in actions:
   assert m==i and i<=v<=15
   if op=='CHECK':assert b in (1,2) and m+b<15;m+=b
   else:assert op=='LOCK' and v==b==int(x['k']);m=0
  assert m==0
  if s.isdigit():assert int(x['priced_ns'])==int(s)*(len(actions)-1)*1000
 net=read(p/'net_check.csv')
 assert len(net)==12300 and len(set((r['key'],r['anchor'],r['variant'],r['m'],r['b']) for r in net))==len(net)
 for r in net:
  assert abs(float(r['U_next'])-float(r['U_lock'])-float(r['rho'])*float(r['fee_us'])*1.e-6-float(r['realized_net']))<1.e-9
 summary=read(p/'fee_summary.csv');once=read(p/'once_summary.csv')
 nums=lambda row,fields:[float(row[k]) for k in fields.split()]
 lines=['# R8 继续判断的成本与单次决策','独立诊断使用 8K 的 127 和 32K 的 119 个严格起点。保留正式参数与全部九组。费用敏感性和 S1～S3 均是折外回放，不能作为在线提速成绩。']
 if (p/'probe.csv').exists():
  aggregate(p)
  ticks=read(p/'pulse.csv')
  lookup={(r['stage'],r['band'],r['b'],r['suffix']):r for r in ticks}
  assert len(lookup)==24
  lines+=['## 判断费核查','正式定价和独立重测都在相同快照固定最终深度和提交路径。双方均在 1 至 m 逐一判断，然后执行完全相同的 b 枚草稿。仅一边在 m+b 处额外调用决策图并读取结果。每对先对三次整轮墙钟差取中位数，再按题、输入长度与间隔取中位数。同步仅用于整轮边界。CPU 等待没有另加到差值上，反向拟合也没有再扣一遍草稿生成费。单位全部为微秒。']
  rows=[]
  for b in ['8K','32K']:
   for j in '12':
    for t in '01':
     r=lookup['timing',b,j,t];v=lookup['probe',b,j,t]
     orig=[float(lookup[s,b,j,t]['delta_us']) for s in ['placeholder','frozen']] if t=='0' else ['—','—']
     rows.append([b,j,t,*orig,*nums(r,'delta_us q25_us q75_us'),*nums(v,'gpu_judge_us cpu_wait_us gpu_gap_before_target_us gpu_draft_span_us')])
  lines+=[tab(['输入','b','后续草稿','原定价','冻结重测','独立净增','Q25','Q75','图内判断','CPU 等待','目标发射前间隔Δ','共同草稿段Δ'],rows),
   '前六个计时统计来自不插探针的配对，GPU 和 CPU 分项来自独立诊断。图内判断用 CUDA Graph 内部事件，包含相应 1 或 2 个置信度计算。CPU 等待用事件同步的起止墙钟，里面可以包含原本就必须生成的草稿。目标发射前间隔为最后一枚草稿完成至目标图重放前的设备时间线跨度差，含元数据准备等影响。各项存在重叠，分别取中位数，不能相加还原整轮墙钟。suffix=1 是额外的同深度配对，比较等待后还有一枚草稿可执行时的差别。']
 lines+=['## 八档额外判断费与冻结 D、D0',
 '所有档位均重新做四个外折的反向拟合。费用仅改 CHECK(1) 和 CHECK(2)，两者取同值。首判按原折原长度收费。D0 拟合时不收额外判断费，部署仍实际等待。0 微秒重拟合逐折复现 D0。按档估计计入表中假设价格，原价重算按冻结训练折费用重新结算同一动作。两项均为模型估算。比较基线为本轮同期分段 k=3 定价时钟。']
 for b in ('8K','32K'):
  lines +=[f'### {b}',tab(['费用 μs','平均 k','k≥4 次','再判起点','b1','b2','净增 token','毛收益 %','按档估计 %','原价重算 %'],[[r['variant'],float(r['k']),r['k4plus'],r['recheck'],r['b1'],r['b2'],r['net'],*nums(r,'gross_pct modeled_pct reprice_pct')] for r in summary if r['band']==b])]
 lines+=['## S1、S2、S3 仅一次判断',
  '各自在 m=1、2、3 时仅从已见置信度选择可达 k。总交付由真实同前缀候选的连续命中和目标补发得到。净增是对分段固定 3 枚的增减，毛吞吐按整轮分段时钟计算，尚未支付这一次判断。打平及 +1% 预算为微秒/轮。',
  tab(['输入','策略','平均 k','k≥4 次','交付','增加','损失','净增','毛 tok/s','毛收益 %','打平预算','+1% 预算'],[[r['band'],r['variant'],float(r['k']),r['k4plus'],r['N'],r['plus'],r['lost'],r['net'],*nums(r,'gross_tok_s gross_pct break_even_us plus1_us')] for r in once])]
 qual=read(p/'single_quality.csv')
 lines +=['## 第四至第八枚的连续接受预测','AUROC 越高代表越能区分值得继续的轮次。Brier 越低越好。预测目标是从首枚起连续命中，不以先前已经接受为条件。',tab(['输入','策略','第几枚','预测均值','实中率','AUROC','Brier','实际提议到此','实际交付此枚'],[[r['band'],r['variant'],r['j'],*nums(r,'mean freq AUROC Brier'),r['attempted'],r['delivered']] for r in qual])]
 lines+=['## 核验范围',f"复算 {sum(int(r['checks']) for r in q):,} 项内部折继续收益，逐项核验 D、D0 的 12,300 个外折反事实收益。未访问封存题，未更新任何正式控制器。逐起点选择见 paths.csv、single_paths.csv，逐动作账本见 net_check.csv。只观察第二枚后判断一次的 S2 在这批起点上毛收益最高。能否转为净收益仍取决于真实的单判耗时和自然轨迹。"]
 (p/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
 (p/'CHECKSUMS.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(p.iterdir()) if f.is_file() and f.name!='CHECKSUMS.sha256'))
if __name__=='__main__':work(Path(sys.argv[1]))
