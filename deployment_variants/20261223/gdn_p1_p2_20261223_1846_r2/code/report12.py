"""Self-contained public-side summaries. Run after post.py only."""
import math,json,csv,sys,os,itertools,hashlib,statistics
from pathlib import Path
import numpy as np
from recheck import get,records,confirm,sha
from collections import defaultdict,Counter
def put(file,items):
 assert items
 with file.open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def f(x):return f'{x:.3f}'
def sg(x):return f'{x:+.3f}'
def ci(x):return '['+', '.join(map(sg,x))+']'
def ratio(vals):return 100*math.expm1(sum(map(math.log,vals))/len(vals))
def geom(vals):return math.exp(sum(map(math.log,vals))/len(vals))
def calc(rows,name):
 def total(k):return sum(float(r[k])for r in rows)
 r=total('rounds');n=total('decode_tokens');t=total('decode_seconds')
 h=[sum(int(x['depth_hist'].split()[i])for x in rows)for i in range(15)]
 return dict(**name,n=len(rows),decode=n/t,e2e=total('output_tokens')/total('seconds'),ttft=total('ttft')/len(rows),k=total('proposed')/r,L=total('accepted')/r,N=n/r,ms=t*1000/r,
   rounds=int(r),verify=int(total('verify_count')),non_emitting=int(total('non_emitting_rounds')),decisions=int(total('decisions')),reads_per_round=total('reads')/r,lock_pct=total('terminal_plus')/r*100,extra_pct=total('one_more')/r*100,
   last_depth15_pct=h[-1]*100/r,wait_per_round_ms=total('wait_ns')/r/1e6,switch_us=total('switch_ns')/r/1e3,output=int(total('output_tokens')),decode_tokens=int(n),decode_seconds=t,seconds=total('seconds'),eos=sum(x['stop']=='stop' for x in rows),limit=sum(x['stop']=='length'for x in rows),**{'k'+str(i+1):a for i,a in enumerate(h)})
def make(d,repo):
 d=Path(d);out=d/'tables';out.mkdir(exist_ok=True);root=d.parent
 checks=confirm(d,repo,root/'GDN_P1_P2_4090')
 (out/'independent_recheck.json').write_text(json.dumps(checks,indent=2))
 gate=get(d/'decision.json');sel=gate['selected'];tau=gate['run_p2'];p1=get(d/'P1/stats.json')
 phases=['P1','P2'] if tau else ['P1']
 phases_stats={ph:get(d/ph/'stats.json') for ph in phases}
 current=get(d/'P2/stats.json' if tau else d/'historical_M1.json')
 branch='P2' if tau else '历史 384'
 models=['9B','4B']
 timing=[];effects=[];audits=[];aux=[];profiles=[];decomp=[];pairs=[]
 for ph in phases:
  rows=[r for i in '01'for r in records(d/ph/f'gpu{i}.csv')]
  arms=['A','B'] if ph=='P1'else ['FULL40','STATIC40','NOEXT40','NOLOCK40']
  for model in models:
   data=[r for r in rows if r['model']==model]
   for i in '01':
    qq=get(d/ph/f'qual_{model}_{i}.json'); gate_rows=get(d/'checks'/(ph+'.gate'))
    v=next(x for x in gate_rows if x['model']==model and int(x['gpu'])==int(i))
    audits.append(dict(phase=ph,model=model,gpu=i,synthetic=v['mapping'],eager_parity=v['parity'],checked_rounds=v['rounds'],checked_actions=v['actions'],encoding_matched=v.get('encoding_matched',0),flush=v['flush'],wrap=v['wrap'],full=v['full'],partial=v['partial'],first_reject=v['first'],graph_decisions=qq['captures']['decisions'],widths='2-16',splits=qq['captures']['target']))
    for z in qq['p12_checks']['rows']:
     arm=z['arm']
     live=[r for r in records(d/'checks'/(ph+'_switch_checks.csv')) if r['model']==model and r['arm']==('FULL40' if arm=='B'and ph=='P2'else arm) and r['gpu']==i and ('speed8' in r['key'])==(z['band']=='speed8')]
     diff=[r for r in live if r['legacy_k']!=r['kstar']]
     can=arm in ('A','B')
     aux.append(dict(phase=ph,model=model,gpu=i,context=z['band'],arm=arm,synthetic=z['comparisons'],legacy_ks_diff=z['legacy_k_diff'] if can else '',legacy_action_diff=z['legacy_action_diff'] if can else '',first_synthetic=json.dumps(z['first_old_difference']) if can else '',qual_live=len(live),qual_diff=len(diff) if can else '',first_live_diff=str(diff[:1]) if can else ''))
   for arm in arms:
    for gpu in ['all','0','1']:
     for ctx in ['all','8K','32K']:
      for ent in ['all','low','high']:
       rr=[x for x in data if x['arm']==arm and gpu in ('all',x['gpu']) and ctx in ('all',x['context']) and ent in ('all',x['entropy'])]
       timing.append(calc(rr,dict(phase=ph,model=model,arm=arm,gpu=gpu,context=ctx,entropy=ent)))
   for ab,v in phases_stats[ph]['models'][model].items():
    x,y=ab.split('/')
    for metric in ('decode','e2e'):
     z=v[metric];effect=dict(phase=ph,model=model,comparison=ab,metric=metric,gain=z['gain_pct'],lo=z['ci95_pct'][0],hi=z['ci95_pct'][1],bonf_lo=z.get('bonferroni6_pct',['',''])[0],bonf_hi=z.get('bonferroni6_pct',['',''])[-1],g0=z['per_card_pct'][0],g1=z['per_card_pct'][1],k8=z['per_length_pct'][0],k32=z['per_length_pct'][1],win=z['prompt_wtl'][0],tie=z['prompt_wtl'][1],loss=z['prompt_wtl'][2])
     effects.append(effect)
    def getr(arm,g,c):return next(s for s in timing if s['arm']==arm and s['model']==model and s['phase']==ph and s['gpu']==g and s['context']==c and s['entropy']=='all')
    for ctx0 in ('8K','32K','all'):
     cells=[(getr(x,i,ctx),getr(y,i,ctx))for i in '01'for ctx in ('8K','32K') if ctx0 in ('all',ctx)]
     def rate(k):return geom([a[k]/b[k]for a,b in cells])
     n,ms,tps=map(rate,['N','ms','decode'])
     assert abs(n/ms-tps)<1e-10
     if ctx0=='all':assert abs(100*(tps-1)-v['decode']['gain_pct'])<1e-9
     decomp.append(dict(phase=ph,model=model,context=ctx0,comparison=ab,delivered_change=100*(n-1),wall_change=100*(ms-1),throughput_change=100*(tps-1),verification_change=100*(rate('verify')-1)))
    for key in sorted({q['key']for q in data}):
     left,right=[[r for r in data if r['arm']==ar and r['key']==key]for ar in (x,y)]
     def tot(rr,k):return sum(float(t[k]) for t in rr)
     pairs.append(dict(phase=ph,model=model,comparison=ab,key=key,gpu=left[0]['gpu'],context=left[0]['context'],entropy=left[0]['entropy'],fold=left[0]['fold'],repeat=len(left),decode_gain=100*(tot(right,'decode_seconds')/tot(left,'decode_seconds')-1),e2e_gain=100*(tot(right,'seconds')/tot(left,'seconds')-1),rounds_diff=tot(left,'rounds')-tot(right,'rounds')))
   if ph=='P1':
    for tag,expected in p1['models'][model]['B/A']['diagnostics_decode_pct'].items():
     part=[r for r in data if ('repeat'+r['repeat']==tag or r['order'][2*int(r['repeat'])-2:2*int(r['repeat'])]==tag)]
     assert len(part)==64
     for k in ('decode_seconds','seconds'):
      by={};cells=[]
      for i,ctx in itertools.product('01',('8K','32K')):
       cell=[r for r in part if r['gpu']==i and r['context']==ctx]
       times=[sum(float(r[k])for r in cell if r['arm']==arm)for arm in ('A','B')]
       cells.append(times[0]/times[1]);by['gpu'+i+'_'+ctx]=100*(cells[-1]-1)
      gain=ratio(cells)
      if k=='decode_seconds':assert abs(gain-expected)<1e-8
      profiles.append(dict(model=model,group=tag,metric='decode' if k=='decode_seconds'else 'e2e',gain=gain,**by))
 for name,rows in [('throughput',timing),('effects',effects),('per_question',pairs),('qualification',audits),('numerics',aux),('order',profiles),('decomposition',decomp)]:put(out/(name+'.csv'),rows)
 logs=get(d/'log_checks.json') if (d/'log_checks.json').exists()else {}
 lines=(d/'ops/timeline').read_text().splitlines();start=int(lines[0].split()[0]);end=int(lines[-1].split()[0])
 duration=end-start
 samples=list(csv.reader(open(d/'ops/gpu.csv')))
 hw=[]
 for line in lines:
  a=line.split()
  if a[1]!='start' or 'formal' not in a[3]:continue
  last=next((b.split()for b in lines if b.split()[2:5]==a[2:5] and b.split()[1]in ('ERROR','done')and int(b.split()[0])>=int(a[0])),None)
  if not last:continue
  from datetime import datetime,timezone
  sub=[list(map(float,r[2:]))for r in samples if r[1].strip()==a[3][-1] and int(a[0])<=datetime.strptime(r[0].split('.')[0],'%Y/%m/%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()<=int(last[0])]
  if sub:
   active=[x for x in sub if x[1]>80] or sub
   hw.append(dict(phase=a[2],gpu=a[3][-1],model=a[4],elapsed=int(last[0])-int(a[0]),sample_count=len(sub),active_count=len(active),max_mib=max(x[0]for x in sub),p50_power_w=statistics.median(x[2]for x in active),p50_temp=statistics.median(x[3]for x in active),p50_sm=statistics.median(x[4]for x in active)))
 if hw:put(out/'hardware.csv',hw)

 L=[];append=L.append;tex=['% Required packages: booktabs, graphicx. Code and values generated from audited records.']
 def table(title,cap,headers,en,items):
  items=list(items)
  append('### '+title+'\n')
  append('| '+' | '.join(headers)+' |');append('|:--|'+'--:|'*(len(headers)-1))
  for cells in items:
   assert len(cells)==len(headers)
   append('| '+' | '.join(map(str,cells))+' |')
  append('')
  tex.extend([r'\begin{table*}[htbp]',r'\centering\small',r'\caption{'+cap+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',' & '.join(en)+r' \\',r'\midrule'])
  for cells in items:tex.append(' & '.join(str(c).replace('%',r'\%').replace('_',r'\_') for c in cells)+r' \\')
  tex.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table*}',''])
 append('# Qwen3.5 自适应 MTP 的统一计分与组件复核\n')
 append('## 选型结论\n')
 gains=[p1['models'][m]['B/A']['decode'] for m in models]
 append('**本轮选用 '+sel+'。** '+'，'.join(m+' 的 B/A 解码吞吐变化为 '+sg(v['gain_pct'])+'%，95% 区间 '+ci(v['ci95_pct'])+'%' for m,v in zip(models,gains))+'。\n')
 append(('两个模型的未舍入下界均严格高于 −0.500%，满足简化条件。选择固定边际价格 0.4 后仍逐轮、逐枚自适应选深。P2 重新测量 FULL40 和三项消融，所有对照仅在同一 P2 批次计算。' if tau else '至少一个模型未确认满足 −0.500% 的容忍线。按预先规则两者保留 M1，不启动 P2。此结果不足以断言 M1 更快。组件表沿用经重新核对的 384 条历史批次，未将历史计时并入 P1。')+' 选型门槛用于判断是否容许简化。只有置信区间整体在零以上才支持正收益。\n')
 append(f'本次有 {len(phases)*256} 条新正式请求。两卡各 {len(phases)*128} 条，全部同卡逐 token 对齐 A1，核对首包、输出长度及终止原因。总控截至完成用时 {duration//60} 分 {duration%60} 秒，包括资格、加载、预热和阶段审核。先前的读回编码预检另列。样本为 32 道已曝光开发题，不代表独立测试。\n')
 append('## P1　同算子 M1 与统一价格\n')
 table('解码与端到端吞吐','Throughput on 32 development prompts. A uses length-specific marginal prices. B uses 0.4. Rates pool counts and times within each length.', ['模型','输入','方法','请求','解码 tok/s','端到端 tok/s','首包 s','平均 k','平均 L','交付/轮','ms/轮'],['Model','Input','Arm','Requests','Decode','E2E','TTFT (s)','Depth','Accepted','Tokens/round','ms/round'],[[r['model'],r['context'],r['arm'],r['n']]+[f(r[k])for k in ('decode','e2e','ttft','k','L','N','ms')]for r in timing if r['gpu']==r['entropy']=='all'and r['context']!='all' and r['phase']=='P1'])
 table('B 相对 A 的配对变化（%）','Paired B/A gains in percent. Per-length gains use equal card weights. Confidence intervals resample prompts.', ['模型','指标','8K','32K','GPU 0','GPU 1','综合','95% 区间','胜/平/负'],['Model','Metric','8K','32K','GPU 0','GPU 1','Overall','95\\% CI','W/T/L'],[[r['model'],r['metric']]+[sg(r[k])for k in ['k8','k32','g0','g1','gain']]+[ci([r['lo'],r['hi']]),'/'.join(str(r[k])for k in ['win','tie','loss'])]for r in effects if r['phase']=='P1'])
 table('按遍和执行顺序拆分 B/A 解码收益（%）','Order and repeat diagnostics for the decode gain in percent. The same prompt is retained across repetitions.', ['模型','第 1 遍','第 2 遍','AB 顺序','BA 顺序'],['Model','Repeat 1','Repeat 2','AB','BA'],[[m]+[sg(p1['models'][m]['B/A']['diagnostics_decode_pct'][tag])for tag in ('repeat1','repeat2','AB','BA')]for m in models])
 append('A、B 都用冻结 F1b 预测头、同一逐枚判断路径、FP32 设备标量和相同形状的图。A 沿用 8K、32K 原价格 0.35338789336984755 和 0.3782330900255322，B 使用 0.4。均先逐项扣除价格再累加，平局取短，保持一步补齐和提前锁定。旧 M1 先累加再减总价格，本次 A 只作同算子对照。B 不能替换旧 M1 基线。偶数折 ABBA，奇数折 BAAB。两遍同题同臂的 k、接受、交付、判断及补齐轨迹逐一核对。\n')
 append('## '+branch+'　冻结策略的组件对照\n')
 if tau:
  table('P2 自然生成','Same-batch P2 ablations. A single measurement per prompt and arm.', ['模型','输入','方法','解码 tok/s','端到端 tok/s','首包 s','平均 k','平均 L','交付/轮','ms/轮'],['Model','Input','Arm','Decode','E2E','TTFT (s)','Depth','Accepted','Tokens/round','ms/round'],[[r['model'],r['context'],r['arm']]+[f(r[k]) for k in ('decode','e2e','ttft','k','L','N','ms')]for r in timing if r['gpu']==r['entropy']=='all'and r['context']!='all' and r['phase']=='P2'])
  append('FULL40 对每题重新运行，动作哈希逐一与 P1 的 B 核对。STATIC40 保留预测和读回，改用静态存活曲线，正常深度为 5。NOEXT40 去掉一步补齐，NOLOCK40 再去掉提前锁定。P2 采用平衡顺序，每题每法一遍。区间反映题间差异，对机器漂移的覆盖有限。\n')
 else:
  append('来自 results/gdn_ablation384_20261223_1607 的历史 M1、STATIC、C500 和 NOLOCK。原 384 条记录的输入、同卡 A1、6 个对照及区间已核对。这里保留原 8 重校正，未运行新的 TAU40 消融。\n')
 comps=['FULL40/STATIC40','NOEXT40/NOLOCK40','FULL40/NOEXT40','FULL40/NOLOCK40'] if tau else ['M1/STATIC','C500/NOLOCK','M1/C500']
 tags=['动态预测','提前锁定','一步补齐','联合效果']
 items=[]
 for mo in models:
  for nm in comps:
   z=current['models'][mo][nm];q=z['decode'];c=q.get('bonferroni6_pct',q.get('bonferroni8_pct_from_original'))
   items.append([mo,nm]+[sg(x)for x in q['per_length_pct']]+[sg(q['gain_pct']),ci(q['ci95_pct']),ci(c)if c else '--',sg(z['e2e']['gain_pct'])])
 table('组件配对收益与统计区间（%）',('P2' if tau else 'Historical M1')+' component gains in percent. Adjusted intervals cover '+('six P2' if tau else 'eight historical')+' primary contrasts.', ['模型','分子/分母','8K','32K','综合','95% 区间','同时区间','端到端'],['Model','Contrast','8K','32K','Overall','95\\% CI','Adjusted CI','E2E'],items)
 for mo in models:
  conclusions=[]
  for name,comp in zip(tags,comps[:3]):
   z=current['models'][mo][comp]['decode'];lc,hc=z.get('bonferroni6_pct',z.get('bonferroni8_pct_from_original'))
   conclusions.append(name+' '+sg(z['gain_pct'])+'%（'+('建议保留' if lc>0 else '建议简化' if hc<0 else '同时区间跨零，暂不能判断')+'）')
  append('**'+mo+'**　'+'，'.join(conclusions)+'。\n')
 append('动态预测保持判断路径不变，提前锁定比较同样不补齐时少做一次判断的效果，一步补齐比较同样允许锁定时多提一枚的效果。各操作存在嵌套关系，收益不能相加。组件建议使用校正区间，不反向更改 P1 决策。\n')
 table('实际判断、锁定和补齐','Controller activity. Extension tags share the existing scalar read. Rates use emitting rounds.', ['阶段','模型','方法','验证轮','判断数','判断/轮','锁定 %','补齐 %','等待 ms/轮','切图 µs/轮'],['Phase','Model','Arm','Verifies','Reads','Reads/round','Lock (\\%)','Extra (\\%)','Wait (ms)','Switch ($\\mu$s)'],[[z['phase'],z['model'],z['arm'],z['verify'],z['decisions']]+[f(z[k])for k in ('reads_per_round','lock_pct','extra_pct','wait_per_round_ms','switch_us')]for z in timing if z['gpu']==z['context']==z['entropy']=='all'])
 append('锁定率按最后一次判断后再提一枚且不重判的轮数计算，包含 m=14 达到上限的情况。补齐率只计最佳深度等于当前 m 仍多提一枚的轮数。两者分母均为有交付的轮数。用同一有符号标量标记补齐，未增加一次 GPU 读回。等待时间包含尚未完成的设备工作，不能当成控制器独占开销。逐深度频数见 [throughput.csv](tables/throughput.csv)。\n')
 table('综合吞吐变化的分解（%）','Throughput equals tokens per round divided by time per round. Changes are multiplicative.', ['阶段','模型','对照','交付/轮','轮耗时','验证轮数','解码吞吐'],['Phase','Model','Contrast','Tokens/round','Round time','Verifies','Decode'],[[r['phase'],r['model'],r['comparison']]+[sg(r[k])for k in ('delivered_change','wall_change','verification_change','throughput_change')]for r in decomp if r['context']=='all'])
 for r in decomp:
  if r['context']!='all' or r['comparison'].endswith('NOLOCK40')and r['comparison'].startswith('FULL'):continue
  dom='轮均交付变化' if abs(math.log1p(r['delivered_change']/100))>abs(math.log1p(r['wall_change']/100))else '轮时变化'
  append(f"{r['model']} {r['comparison']} 每轮交付 {sg(r['delivered_change'])}%，轮时 {sg(r['wall_change'])}%，净吞吐 {sg(r['throughput_change'])}%。两项"+('相互抵消，' if r['delivered_change']*r['wall_change']>0 else '方向相互加强，')+'幅度较大的是'+dom+'。\n')
 append('## 统计、验收与复现\n')
 append('两张普通 RTX 4090，每卡 TP1、batch 1，依次运行 Qwen3.5-9B 与 4B。使用同卡历史输入、非思考模板、seed 1、贪心、自然 EOS 或 4,096 枚。BF16 权重和完整 KV、FP32 GDN、32 槽 ReplaySSM、32 路分组 Split-KV、aligned2 和 CUDA Graph。验证宽度为 k+1。资格和预热不计时。9B 输入维度为 4,096，embedding 和输出头分离。4B 为 2,560，共享两者。两模型各核对 15 份 MTP 参数。\n')
 append('纯解码吞吐按首个非空包后的交付总量除以首包至结束的秒数。端到端含预填充及首包。绝对吞吐按输入档汇总两卡，增益在每个卡和输入档独立计算后，对四个比值取等权几何平均。轮均交付和轮时以有交付轮数为分母。对分包时钟和逐轮动作独立重建，以同交付量逆时间比复核。所有脚本均保留原始精度。\n')
 append('固定 GPU × 输入档 × 熵的八个分层，每层 4 题。按分层字符串元组和题目键排序。PCG64 种子 446，按题有放回重采样 10,000 次，保留同题所有方法、遍次及模型。逐项使用 2.5% 和 97.5% 线性分位点。'+('P2 六个主要对照另用 0.05/12 与 1−0.05/12 分位点。'if tau else '原消融保留原批次同时区间。')+'\n')
 append('逐轮、分包、执行回执和审计按阶段保存。参见[配置](configuration.json)、[资格复核](tables/qualification.csv)、[逐题对照](tables/per_question.csv)、[选型](decision.json)、[独立复算](tables/independent_recheck.json)、[异常记录](ANOMALIES.md)和[复现方法](REPRODUCE.md)。\n')
 (d/'REPORT.md').write_text('\n'.join(L).strip()+'\n')
 (d/'tables.tex').write_text('\n'.join(tex).strip()+'\n')
 if logs:
  formal=[r for r in logs['logs']if '-formal' in r['file']]
  exp=len(phases)*4
  assert len(formal)>=exp
  note=['# 资格与异常记录','',f'正式引擎启动 {len(formal)} 次，追加启动 {len(formal)-exp} 次。正式请求完成 {sum(x["completed"]for x in formal)} 条，错误堆栈 {sum(x["tracebacks"]for x in formal)} 个，运行期编译警告 {sum(x["late_compile"]for x in formal)} 条。收到第一包后的全部解码时间均保留。','',
  '第一版资格测试发现旧动作日志中无法区分最佳深度为 m 和 m+1 的锁定。未启动第一版正式请求。保留旧资格回执，在独立批次将前者在既有单次标量中标记为 m+16，主机按 m+1 执行。新旧资格逐轮核对候选、argmax、接受和环形状态。分数和停止逻辑不变。','',
  '构造的平局及邻近浮点样例会暴露旧 M1 先累加再扣总价的舍入偏差。首个差异见 numerics.csv，数组顺序为观察深度、合成样例索引、旧深度、新深度。索引 0 表示恰等于价格，1、2 表示相邻下浮点值、上浮点值。资格真实动作比较另列。相同合成样例跨卡重复，不当成独立题。','',
  '可选多模态处理器的 numba 导入提示与纯文本推理分列。锁定与补齐诊断不增加正式同步点。日志只导出检查计数及摘要。完整日志与原始输入输出仅保留在授权机。']
  (d/'ANOMALIES.md').write_text('\n'.join(note)+'\n')
 print('checked',checks,gate,flush=True)
if __name__=='__main__':
 d=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'sanitized'
 make(d,d.parent/'repo')

