"""Local read-only analysis of exported aggregates. No engine, private prompts or original tokens."""
import csv, math, json, hashlib, sys
from pathlib import Path
from statistics import geometric_mean as gm
from collections import defaultdict
assert __debug__
P=Path(sys.argv[1]).resolve()
def load(f):return json.loads((P/f).read_bytes())
def rows(f):
 with (P/f).open(encoding='utf-8-sig') as f0:return list(csv.DictReader(f0))
def write(f,r):
 with (P/f).open('w',encoding='utf-8-sig',newline='') as g:
  q=csv.DictWriter(g, list(r[0]));q.writeheader();q.writerows(r)
def tab(header,rs):
 line=lambda v:'| '+' | '.join(str(x) for x in v)+' |'
 return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*[line(v) for v in rs]])
def pct(x):return f'{x:+.3f}%' if abs(x)>.0005 else '0.000%'
def fmt(v):return f'{v:.3f}'
def diff(a,b):return 100*(a/b-1)
def stime(t):
 m=int(t//60);return f'{m} 分 {t-m*60:.3f} 秒'
order=['Native3','Segmented3','D','D0']+[f'{family}{m}a{a}' for family in ('S','Strict') for m in range(1,4) for a in (100,90,80,70,60)]+[f'S{m}w{w}' for m in (2,3) for w in (12,15,20)]+['Probe2','Probe3','Feed0','Feed5']
bands=['8K','32K']
slots=[(b,c) for b in bands for c in 'AB']
def design(phase):
 r=rows(phase+'/rates.csv')
 counts=rows(phase+'/counts.csv');meta=load(phase+'/audit.json');sel=load(phase+'/selection.json')
 t=meta['totals'];expected=352 if phase=='screen' else 48
 assert t['A1_match']==t['requests']==expected==sel['matched']
 assert meta['integrity']=='all'
 names=order if phase=='screen' else ['Native3']+load('screen/selection.json')['shortlist']
 v={(x['method'],x['band'],x['card']):x for x in r}
 assert len(v)==len(r)==4*len(names)
 count={(x['method'],x['band']):x for x in counts}
 ranking={x['method']:x for x in rows(phase+'/ranking.csv')}
 agg={};flat=[];combined=[]
 for name in names:
  per=[];rel=[];rel2=[]
  for b in bands:
   a=[v[name,b,c] for c in 'AB'];n=[v['Native3',b,c] for c in 'AB']
   s=count[name,b]
   d={k:int(s[k]) for k in s if k not in ('band','method')}
   den=d['rounds'];assert den==sum(int(x['rounds']) for x in a)
   time=sum(int(x['rounds'])*float(x['us_per_round']) for x in a)
   assert d['k4plus']==sum(int(x['k'+str(i)]) for x in a for i in range(4,16))
   assert d['hit4']==sum(int(x['accepted4']) for x in a)
   rate=lambda x:float(x['decode_tps']);e2e=lambda x:float(x['e2e_tps'])
   ratios=[rate(x)/rate(y) for x,y in zip(a,n)];rel.extend(ratios)
   ratios2=[e2e(x)/e2e(y) for x,y in zip(a,n)];rel2.extend(ratios2)
   dt=100*(gm(ratios)-1);et=100*(gm(ratios2)-1)
   assert abs(dt-float(ranking[name][b+'_pct']))<1e-7
   data=dict(method=name,band=b,decode_pct=dt,e2e_pct=et,A_tok_s=rate(a[0]),B_tok_s=rate(a[1]),
      A_pct=100*(ratios[0]-1),B_pct=100*(ratios[1]-1),rounds=den,mean_k=d['sum_k']/den,k4plus_pct=100*d['k4plus']/den,
      accept4_pct=100*d['hit4']/den,accept4_cond_pct=100*d['hit4']/d['k4plus'] if d['k4plus'] else None,
      read_per_round=d['reads']/den,committed=d['actual']/den,ms_per_round=time/den/1000,
      winner_votes=sum(z>1 for z in ratios),**{k0:d0 for k0,d0 in d.items() if k0!='rounds'})
   agg[name,b]=data;per.append(data);flat.append(data)
  z=dict(method=name,decode_pct=100*(gm(rel)-1),e2e_pct=100*(gm(rel2)-1),positive=sum(t>1 for t in rel))
  assert abs(z['decode_pct']-float(ranking[name]['overall_pct']))<1e-7
  assert abs(z['e2e_pct']-float(ranking[name]['e2e_pct']))<1e-7
  for item in per:
   for field in ('decode_pct','e2e_pct','A_pct','B_pct'):z[item['band']+'_'+field]=item[field]
  cnt=lambda field:sum(item[field] for item in per)
  w=cnt('rounds')
  z.update(rounds=w,mean_k=cnt('sum_k')/w,depth4_pct=100*cnt('k4plus')/w,attempt4=cnt('k4plus'),accepted4=cnt('hit4'),delivered4=cnt('delivered4'),reads=cnt('reads'),read_per_round=cnt('reads')/w,
    committed=cnt('actual')/w,ms_per_round=sum(item['ms_per_round']*item['rounds'] for item in per)/w,decode_tokens=cnt('actual'),stops=cnt('stop'),limits=cnt('length'))
  agg[name]=z;combined.append(z)
 assert sum(i['rounds'] for i in combined)==t['rounds']
 positive=sorted([i for i in combined if i['method'] not in ('Probe2','Probe3','Native3','Segmented3')],key=lambda x:(-x['decode_pct'],x['method']))
 assert [i['method'] for i in positive[:2]]==sel['shortlist']
 for rank,row in enumerate(positive,1):row['rank']=rank
 for row in combined:row.setdefault('rank','')
 write(phase+'/band_metrics.csv',flat);write(phase+'/methods.csv',combined)
 return agg,v,sel,meta,positive
scr,raw,sel,sm,rank=design('screen')
co,rc,sel2,cm,rank2=design('confirm')
assert sm['bundle_sha']==cm['bundle_sha'] and sm['control_sha']==cm['control_sha']
winners=sel['shortlist']
assert len(winners)==2 and len(rank)==40 and len(rank2)==2
off={(z['method'],z['band']):z for z in rows('offline_checked.csv')}
assert len(off)==86
def rtab(agg,methods):
 return tab(['方法','8K 解码','32K 解码','综合解码','端到端','正向格','平均 k','k≥4','接受≥4 次','读回次数','读回/轮','交付/轮','ms/轮'],
 [[m,*[pct(x[f]) for f in ('8K_decode_pct','32K_decode_pct','decode_pct','e2e_pct')],str(x['positive'])+'/4',fmt(x['mean_k']),fmt(x['depth4_pct'])+'%',x['accepted4'],x['reads'],fmt(x['read_per_round']),fmt(x['committed']),fmt(x['ms_per_round'])] for m in methods for x in [agg[m]]])
def direction(a,b):
 return '正转负' if a>0>b else '负转正' if a<0<b else ('两次为正' if a>0 and b>0 else '两次均未超过')
def detail(agg,methods):
 return tab(['方法','输入','卡 A tok/s','卡 B tok/s','A Δ','B Δ','解码 Δ','端到端 Δ','平均 k','尝试 ≥4','接受 ≥4','读回/轮','交付/轮','ms/轮'],
 [[m,b,fmt(z['A_tok_s']),fmt(z['B_tok_s']),pct(z['A_pct']),pct(z['B_pct']),pct(z['decode_pct']),pct(z['e2e_pct']),fmt(z['mean_k']),z['k4plus'],z['hit4'],fmt(z['read_per_round']),fmt(z['committed']),fmt(z['ms_per_round'])] for m in methods for b in bands for z in [agg[m,b]]])


def joint(m,phase):
 d=co if phase=='confirm' else scr
 return '\n'.join([f"**{m}**　"+'，'.join([f"{b} 解码 {pct(d[m,b]['decode_pct'])}、端到端 {pct(d[m,b]['e2e_pct'])}" for b in bands])+f"。综合解码 {pct(d[m]['decode_pct'])}，端到端 {pct(d[m]['e2e_pct'])}，四格中 {d[m]['positive']} 格解码快于 Native3。"])
timing=load('elapsed.json')
idcheck=load('identity.json')
for phase,a in [('screen',scr),('confirm',co)]:
 val=idcheck[phase]
 assert val['pairs']==(8 if phase=='screen' else 16)
 assert val['D_rounds']==a['D']['rounds'] and val['S1_rounds']==a['S1a100']['rounds']
 assert 0<=val['matched_actions']<=val['matched_paths']<=val['pairs']
assert timing['completed'] and timing['all_s']>0

lines=['# Ling-3.0-tiny R8 自适应草稿深度快测与换题复核','## 换题复核结果']
for m in winners:lines.append(joint(m,'confirm'))
default='两位入围者都没有在四个单元中稳定超过原生固定 3 枚。' if max(co[w]['positive'] for w in winners)<4 else '至少一位入围者在本次四格均为正，仍需独立样本验证。'
lines.append(default+' 只测了两批各 8 道已曝光开发题。初筛和复核分别计分，单次轮次和两遍请求不能当成独立题目。')
lines+=['### 同卡同题复核',detail(co,['Native3',*winners]),'### 入围方案的方向变化',
 tab(['方法','初筛 8K','复核 8K','初筛 32K','复核 32K','初筛综合','复核综合','综合方向','复核端到端','复核正向格'],[[m,*[pct(d[m,b]['decode_pct']) for b in bands for d in [scr,co]],pct(scr[m]['decode_pct']),pct(co[m]['decode_pct']),direction(scr[m]['decode_pct'],co[m]['decode_pct']),pct(co[m]['e2e_pct']),str(co[m]['positive'])+'/4'] for m in winners]),
 rtab(co,['Native3',*winners])]
split=[]
for phase in ['screen','confirm']:
 for item in rows(phase+'/strata.csv'):
  if item['method'] not in winners or item['metric']!='decode':continue
  split.append([item['method'],'初筛' if phase=='screen' else '复核',str(item['prompt_wins'])+'/8',pct(float(item['prompt_median_pct'])),*[pct(float(item[b+'_'+e+'_pct'])) for b in bands for e in ('high','low')],pct(float(item['rep1_pct'])),pct(float(item['rep2_pct'])) if 'rep2_pct' in item else '—'])
assert len(split)==4
lines+=['### 复核的选深分布与端到端速度',tab(['方法','输入','总轮数','k=1','k=2','k=3','k≥4','读回总数','卡 A 端到端 tok/s','卡 B 端到端 tok/s','卡 A 端到端增益','卡 B 端到端增益'],[[m,b,co[m,b]['rounds'],*[sum(int(rc[m,b,c]['k'+str(k)]) for c in 'AB') for k in (1,2,3)],co[m,b]['k4plus'],co[m,b]['reads'],*[fmt(float(rc[m,b,c]['e2e_tps'])) for c in 'AB'],*[pct(float(rc[m,b,c]['e2e_vs_native_pct'])) for c in 'AB']] for m in ['Native3',*winners] for b in bands])]
lines+=['### 入围者的题间差异与重复波动',tab(['配置','阶段','赢题数','按题中位数','8K 高熵','8K 低熵','32K 高熵','32K 低熵','第 1 遍综合','第 2 遍综合'],split),'赢题数和按题中位数先把同一题的两遍合并。熵分组每格只有两题，取两张卡各一道题的解码比值几何平均。单遍综合仍按四格计算。这些仅作敏感性观察，不能用来替换主排名。']
lines+=['### 两个入围方案是否真的做了不同选择',tab(['阶段','同题同遍配对','选深与提交全同','所有判断动作全同','D 总轮数','S1a100 总轮数','D 多次判断轮数'],[[title,x['pairs'],x['matched_paths'],x['matched_actions'],x['D_rounds'],x['S1_rounds'],x['D_multiple_reads']] for ph,title in [('screen','初筛'),('confirm','复核')] for x in [idcheck[ph]]]),'按请求逐轮核对进入该轮前的提交位置、最终深度、连续接受数、交付量和动作序列。一对请求中只要有一轮不同，就不计入全同。']
lines+=['## 完整性与计时口径',
 tab(['阶段','题数','方法','遍数','输出上限','请求','A1 一致','EOS','触顶','验证轮','启动至汇总'],[[phase,8,n,reps,cap,t['requests'],t['A1_match'],t['stop'],t['length'],t['rounds'],stime(a['stage_s'])] for phase,n,reps,cap,a in [('初筛',44,1,512,sm),('换题',3,2,1024,cm)] for t in [a['totals']]]),
 f"从进入执行脚本到两个阶段退出共用 {stime(timing['all_s'])}，包括 CPU 拟合、装载、编译、预热、校验和写盘。各阶段用时取首个引擎启动到该阶段报告落盘。表中的吞吐只按请求窗口计时。首包均为 1 枚，解码计时从首包到请求结束，端到端从调用引擎到请求结束。输出上限包含首枚。短题遇 EOS 即停。所有正式请求均重新检查输入摘要、逐 token 输出、实际交付、停止原因、引擎退出和收据哈希。",
 '两张普通 RTX 4090 各自 TP1、batch 1。卡 A 为 GPU1，卡 B 为 GPU0。每档每卡 1 高熵和 1 低熵题。复核反转熵分配和折的用卡，按第一次的逆序再跑一遍。同题所有方法固定在同一张卡。每卡每档按总 token / 总秒数算吞吐。分档收益取同档两卡比值的几何平均，综合收益取四格比值的几何平均后减一。A 和 B 的题不同，无法把卡差异与题目难度分离。',
 '模型使用 R8 冻结草稿和后训练 Ling 目标。SGLang 0.5.19、FP32 KDA、32 槽 ReplaySSM、BF16 权重及完整 KV、目标及延伸各 16 路 Split-KV、CUDA Graph、NEXTN 单链 top-1、非思考贪心和 seed 1。验证宽度为 k+1，输出逐条与普通解码 A1 同长度前缀核对。',
 '每轮计数包含目标补发的实际交付量。第 4 枚接受次数按首拒前至少连续命中 4 枚计，输出末端可能裁剪，实际交付到第 4 枚的次数另列在 counts.csv 的 delivered4。读回次数专指草稿选深动作的设备到主机读取，不包括引擎本身的接受计数。平均深度和每轮时长按全部有效验证轮加权。']
lines+=['## 初筛全部 44 组',
 '先列 4 个固定和费用对照，再按综合解码收益从高到低列 40 个自适应候选。前两名按冻结规则入围。解码和端到端增益以同卡同题的 Native3 为基准。k≥4 列为至少提议 4 枚的轮次占比。未合并两轮成绩。',
 rtab(scr,['Native3','Segmented3','Probe2','Probe3']+[z['method'] for z in rank]),
 '### 各类候选在初筛中的最高点']
fam=[('首枚单判','S1a'),('第 2 枚单判','S2a'),('第 3 枚单判','S3a'),('逐枚重判','Strict'),('第 4–8 枚正例加权',('S2w','S3w')),('跨轮反馈','Feed'),('动态间隔','D')]
bests=[(label,next(z for z in rank if z['method'].startswith(prefix))) for label,prefix in fam]
lines+=[tab(['方法族','初筛最高点','8K','32K','综合解码','端到端','换题综合'],[[label,z['method'],pct(z['8K_decode_pct']),pct(z['32K_decode_pct']),pct(z['decode_pct']),pct(z['e2e_pct']),pct(co[z['method']]['decode_pct']) if z['method'] in co else '未入围'] for label,z in bests]),
 f"40 个自适应方案中有 {sum(z['decode_pct']>0 for z in rank)} 个初筛综合解码为正。各类最高点受事后筛选影响。只有入围者有第二批结果。"]
lines+=['## 44 组实际速度','单位为 tok/s。A、B 各自按对应题目的总交付量除以总计时，解码列从首包之后起算。端到端列包含预填充。正负百分数与上表采用相同的四格等权规则。',
 tab(['方法','8K A','8K B','32K A','32K B','综合解码增益','8K A 端到端','8K B 端到端','32K A 端到端','32K B 端到端','综合端到端增益'],
 [[m,*[fmt(float(raw[m,b,c]['decode_tps'])) for b,c in slots],pct(scr[m]['decode_pct']),*[fmt(float(raw[m,b,c]['e2e_tps'])) for b,c in slots],pct(scr[m]['e2e_pct'])] for m in sorted(order,key=lambda m:(-scr[m]['decode_pct'],m))])]
lines+=['## 第二枚后单次决定和逐枚重判',
 'S2 看完两枚决定最终深度。Strict2 从两枚起判断，每次只多提一枚再判断。α 只改变决策时使用的价格，实际时钟没有折扣。尝试和命中次数以验证轮为单位，解码增益基于每卡同题的总量比。']
for b in bands:
 ids=['Native3','Segmented3']+[prefix+str(a) for a in (100,90,80,70,60) for prefix in ('S2a','Strict2a')]
 lines+=[f'### {b}',tab(['方案','平均 k','k≥4','尝试数','实际接受≥4','尝试后命中','读回/轮','提交/轮','ms/轮','对原生解码'],[[m,fmt(x['mean_k']),fmt(x['k4plus_pct'])+'%',x['k4plus'],x['hit4'],fmt(x['accept4_cond_pct'])+'%' if x['k4plus'] else '—',fmt(x['read_per_round']),fmt(x['committed']),fmt(x['ms_per_round']),pct(x['decode_pct'])] for m in ids for x in [scr[m,b]]])]
 x=scr['S2a100',b];y=scr['S2a60',b]
 lines.append(f"把 S2 的价格从 1.0 调到 0.6，平均深度从 {fmt(x['mean_k'])} 到 {fmt(y['mean_k'])}，每 100 轮连续接受到第 4 枚从 {fmt(x['accept4_pct'])} 到 {fmt(y['accept4_pct'])}。每轮提交变化 {diff(y['committed'],x['committed']):+.3f}%，每轮耗时变化 {diff(y['ms_per_round'],x['ms_per_round']):+.3f}%。对原生固定 3 的解码收益从 {pct(x['decode_pct'])} 到 {pct(y['decode_pct'])}。")
lines+=['## 一次判断的开销和多猜一枚的成本',
 'Probe2、Probe3 与 Segmented3 均实际验证 3 枚草稿，已逐轮核对相同前缀、接受长度及交付数。下表是各卡 Probe 的解码微秒/轮减 Segmented3 的微秒/轮。负值表示此次短测没有分辨出额外时间，不能据此推断判断让算子加速。单判差值不用于线性外推多次判断费用。',
 tab(['输入','卡 A Probe2','卡 B Probe2','卡 A Probe3','卡 B Probe3','历史 3→4 中位数 μs/轮'],[[b,*[fmt(float(raw[m,b,card]['extra_vs_seg_us'])) for m in ('Probe2','Probe3') for card in 'AB'],fmt(float(off['Segmented3',b]['median_extra_3_to_4_us']))] for b in bands]),
 '选深代码先发出 GPU 判断图和异步拷贝，随后在 device43.py 的 readback 中等待事件。Probe3 在第三枚生成后等待，此时还没有发射验证。这里观察到的差额可能包括原本能与 CPU 重叠的工作，不能全算作预测器的 GPU 算力成本。历史 3→4 列来自 P4.3 的同前缀分段整轮时钟。每个深度各取三次中位数，先在同一起点相减再取档内中位数。它包含额外提案、验证和延伸的影响。它与本轮自然生成的增量判断费分开，二者的输入位置和采样不同。',
 '### 动态间隔、加权与反馈',detail(scr,['Native3','D','D0','S2a100','S2w12','S2w15','S2w20','S3a100','S3w12','S3w15','S3w20','Feed0','Feed5'])]


for b in bands:
 x,y=scr['D',b],scr['D0',b]
 lines.append(f"{b} 下 D0 相对 D 每轮提交 {pct(diff(y['committed'],x['committed']))}，每轮耗时 {pct(diff(y['ms_per_round'],x['ms_per_round']))}，读回从 {fmt(x['read_per_round'])} 到 {fmt(y['read_per_round'])} 次/轮。D0 只在拟合时不计额外判断费，GPU 仍要执行这些判断。")
lines+=['正例加权只改变第 4 至第 8 个位置的轻量预测头损失，校准不变。每个折、观察位置的权重 1 基线先独立重拟合，最大参数差为 '+fmt(sm['cpu_weight1_max_error'])+'。跨轮反馈每请求重置，Feed5 的探索占用也进入计时。两种反馈不使用草稿判断图，表中读回 0 次仅指没有该动作读回。它们只作为简化对照。',
 '## 同前缀离线回放',
 '8K 有 127 个起点，32K 有 119 个。用独立脚本复算 43 组共 10,578 个动作，并与历史诊断交叉核对 S1、S2、S3 原价的 738 个动作。表中只给相对 Segmented3 的毛收益和每轮打平预算，未扣控制器的判断、读回与切换。负预算表示即使这部分完全免费也无法达到对照。反馈只看稀疏起点。附件 public_proxy.csv 使用更早的 P4.1 原生时钟，未并入表中。',
 tab(['方法','8K 毛收益','8K 预算 μs','32K 毛收益','32K 预算 μs'],[[m,*[fmt(float(off[m,b]['us_available_per_round'])) if cost else pct(float(off[m,b]['gross_vs_segmented3_pct'])) for b in bands for cost in (False,True)]] for m in order if m!='Native3']),
 '## 可复核材料',
 '精确值见各阶段的 methods.csv、band_metrics.csv、rates.csv、counts.csv、ranking.csv 和 audit.json。publish_summary.py 从脱敏汇总核验四格比值。完整逐请求表与原始日志仅保留在授权机。公开输出不含原文、token、逐轮特征、设备标识或权重。']
if (P/'decision.md').exists():
 lines.insert(5,(P/'decision.md').read_text().strip())
(P/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
print('summary',[(m,pct(scr[m]['decode_pct']),pct(co[m]['decode_pct']),pct(co[m]['e2e_pct'])) for m in winners])
