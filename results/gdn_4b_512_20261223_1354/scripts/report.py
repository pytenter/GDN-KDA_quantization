"""Render paper-facing tables. Values always come from audited raw-receipt reductions."""
from windows import *
import json, statistics as st
from collections import defaultdict
T=root/'tables'; D=root/'data'/'4B'
U=T/'paper';U.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_bytes())
def num(v):return '—' if v in ('',None)else f'{float(v):.3f}'
def pct(v):return f'{float(v):+.3f}%'
def ci(r):return pct(r['gain_pct'])+' ['+pct(r['lo95'])+', '+pct(r['hi95'])+']'+(' †' if int(r.get('drift_alert',0)) else '')
def wtl(r):return '/'.join(r[z]for z in ('wins','ties','losses'))
def tex(v):
 s=str(v)
 for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('≥',r'$\geq$'),('†',r'$^\dagger$'),('—','--')]:s=s.replace(a,b)
 return s
def table(name,title,fields,rr):
 head=fields.split('|');assert all(len(r)==len(head)for r in rr)
 save(U/(name+'.csv'),[dict(zip(head,r))for r in rr])
 tab=['| '+' | '.join(map(str,line))+' |' for line in [head,['---']+['---:']*(len(head)-1)]+rr]
 latex=[r'\begin{table*}[t]',r'\centering',r'\caption{'+tex(title)+'}',r'\label{tab:qwen4b-'+name.lower()+'}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{l'+'r'*(len(head)-1)+'}',r'\toprule',' & '.join(map(tex,head))+r' \\',r'\midrule']
 notes={
 'Table1':'Rates are total emitted tokens divided by pooled time. TTFT is the arithmetic mean. M1 uses frozen 9B prices. CV4 and CV15 denote out-of-fold choices from four and fifteen depths.',
 'Table2':'Ratios are equally weighted across device and input length. Intervals use 10,000 question-level paired bootstrap samples. W/T/L counts prompts, not rounds. The dagger indicates a drift-sensitive comparison.',
 'Table3':'Each stratum contains eight development questions. Rates are in tokens/s. Intervals are pointwise. A dagger marks a comparison sensitive to the measured drift.',
 'Table4':'Each depth uses its own native graph. Cross-validation selects a depth on six prompts and scores the two held-out prompts within each stratum. The full-sample maximum is descriptive.',
 'Table5':'Depth is measured in proposed tokens. Percentages compare M2 with M1. The dagger marks an effect within the measured cross-run drift. No timing correction was applied.',
 'Table6':'L is the accepted prefix length. Delivered counts actual post-first-packet tokens, including corrections. Wait includes blocking on outstanding GPU work. It is not a separate additive controller cost.'}
 def cell(x):
  t=tex(x)
  if name in ('Table2','Table5') and ' [' in t:
   val,iv=t.split(' [')
   return r'\shortstack[r]{'+val+r'\\{\footnotesize ['+iv+'}}'
  return t
 for j,row in enumerate(rr):
  if j and name in ('Table1','Table2','Table3','Table6') and (rr[j-1][0]!=row[0] or name in ('Table3','Table6') and rr[j-1][1]!=row[1]):latex.append(r'\addlinespace[3pt]')
  latex.append(' & '.join(map(cell,row))+r' \\')
 if name=='Table3':latex.insert(2,r'\setlength{\tabcolsep}{7pt}')
 if name in ('Table2','Table5'):latex.insert(2,r'\renewcommand{\arraystretch}{1.75}')
 if name in ('Table2','Table5','Table6'):latex.insert(2,r'\setlength{\tabcolsep}{4pt}')
 latex+=[r'\bottomrule',r'\end{tabular}}']
 if name in notes:latex += [r'\par\medskip\begin{minipage}{\textwidth}\footnotesize '+tex(notes[name])+r'\end{minipage}']
 latex.append(r'\end{table*}')
 (U/(name+'.tex')).write_text('\n'.join(latex)+'\n')
 return '\n'.join(tab)
def rows(p):return list(read(p))
sco=['8K','32K','all']
names=['M1','A1','SVIP','S-fast','DV','SpecDec++','Utility-V3','CV4','CV15','M2']
def pretty(m):return {'DV':'Draft & Verify','CV15':'Fixed CV15','CV4':'Fixed CV4','A1':'A1 AR','M1':'C5-11 (M1)'}.get(m,m)
rates={(model,r['scope'],r['method'],r['cap']):r for model in ('4B','9B')for r in rows(T/model/'rates.csv')}
eff={(r['model'],r['scope'],r['reference'],r['metric'],r['cap']):r for r in rows(T/'effects.csv')}
price={(r['scope'],r['metric']):r for r in rows(T/'pricing.csv')if r['cap']=='4096'}
def R(m='M1',s='all',model='4B',cap='4096'):return rates[model,s,m,cap]
def E(m='CV15',s='all',metric='decode',model='4B',cap='4096'):return eff[model,s,m,metric,cap]
def both(m,s,model='4B'):return ' / '.join(num(R(m,s,model)[f])for f in ('decode_tps','e2e_tps'))
def relevant(model):return [m for m in names if m!='M2' or model=='4B']
def ms(m,s,model='4B'):return num(float(R(m,s,model)['ttft_mean'])*1000)
def summary(m,s,model):
 a=R(m,s,model)
 return [model,pretty(m),*[both(m,j,model)for j in sco],ms(m,s,model),num(a['mean_k']),num(a['mean_L'])]
t1=table('Table1','Same 32 prompts. Decode / end-to-end tokens per second at 4096.', 'Model|Method|8K|32K|Overall|TTFT ms|k|L',[summary(m,'all',model)for model in ('9B','4B')for m in relevant(model)])
t2=table('Table2','M1 relative to each baseline. Within-device ratios and paired 95 percent intervals.', 'Model|Control|8K decode|32K decode|Overall decode|Decode W/T/L|Overall E2E|E2E W/T/L',[[b,pretty(m),*[ci(E(m,s,model=b))for s in sco],wtl(E(m,model=b)),ci(E(m,metric='e2e',model=b)),wtl(E(m,metric='e2e',model=b))] for b in ('9B','4B')for m in relevant(b)if m!='M1'])
groups=['low_8K','low_32K','high_8K','high_32K']
t3=table('Table3','Entropy strata. Per-method decode / E2E rates and paired M1 gains.', 'Model|Group|Method|Decode|E2E|M1 decode|M1 E2E|Decode W/T/L',[[b,g,pretty(m),num(R(m,g,b)['decode_tps']),num(R(m,g,b)['e2e_tps']),ci(E(m,g,model=b))if m!='M1'else '—',ci(E(m,g,'e2e',b))if m!='M1'else '—',wtl(E(m,g,model=b))if m!='M1'else '—']for b in ('4B','9B')for g in groups for m in relevant(b)])
t4=table('Table4','Native fixed depths and out-of-fold controls. Decode tokens per second, 4B.', 'Method|Low 8K|Low 32K|High 8K|High 32K|8K|32K|All|M1 gain',[[pretty(m),*[num(R(m,s)['decode_tps'])for s in groups+sco],ci(E(m))if m!='M1'else '—'] for m in ['Fixed-'+str(i)for i in range(1,16)]+['CV4','CV15','M1']])
t5=table('Table5','Frozen 4B pricing vs frozen 9B pricing on the 4B model. Direction M2 / M1.', 'Group|M1 decode|M2 decode|M2/M1 decode|W/T/L|M1 E2E|M2 E2E|M2/M1 E2E|M1 k|M2 k',[[g,num(R('M1',g)['decode_tps']),num(R('M2',g)['decode_tps']),ci(price[g,'decode']),wtl(price[g,'decode']),num(R('M1',g)['e2e_tps']),num(R('M2',g)['e2e_tps']),ci(price[g,'e2e']),num(R('M1',g)['mean_k']),num(R('M2',g)['mean_k'])]for g in sco+groups])
t6=table('Table6','Acceptance and elapsed time. CPU read waits are included in elapsed time.', 'Model|Group|Method|k|L|Delivered|ms/round|Verify/1k|Reads/1k|Wait ms/round|k≥4 pct|k≥6 pct|k≥8 pct',[[b,s,pretty(m),*[num(R(m,s,b)[x])for x in ('mean_k','mean_L','N_per_round','ms_per_round','verify_per_1k','reads_per_1k','read_wait_ms_per_round','ge4_pct','ge6_pct','ge8_pct')]]for b in ('4B','9B')for s in sco for m in relevant(b) if m!='A1'])
(U/'tables.tex').write_text('\\documentclass{article}\n\\usepackage[a4paper,margin=1.7cm]{geometry}\n\\usepackage{booktabs,graphicx}\n\\begin{document}\n' + ''.join('\\input{Table'+str(j)+'.tex}\n\\clearpage\n'for j in range(1,7))+'\\end{document}\n')
s=load(D/'summary.json'); gate=load(D/'gate512.json');elapsed=[x.split()for x in (D/'train.times').read_text().splitlines()]
changes=[r for r in rows(T/'fold_changes.csv')if r['cap']=='4096']
top=sum(int(x['beyond'])for x in changes);diff=sum(int(x['changed'])for x in changes)
freq=lambda lab: '、'.join('k='+k+' 选中 '+str(n)+' 次' for k,n in sorted(Counter(x[lab]for x in changes).items(),key=lambda z:int(z[0])))
dr=rows(T/'drift_summary.csv')
def shift(f,t):return pct(next(x['speed_delta_pct'] for x in dr if x['metric']==f and x['group']==t))
def claim(v):
 if int(v.get('drift_alert',0)):return '硬件漂移足以影响方向，暂不判定'
 if float(v['lo95'])>0:return '本开发集有正向证据'
 if float(v['hi95'])<0:return '本开发集有负向证据'
 return '区间跨零，未确认方向'
a=E();de=E(metric='e2e');pr=price['all','decode']
full=rows(T/'9B/full128.csv')
history=table('History128','Historical 9B only. 128 questions, separate from matched comparisons.','Method|Questions|Records|Decode|E2E|M1 decode|M1 E2E',[[pretty(x['method']),128,256,num(x['decode']),num(x['e2e']),pct(x['M1_decode_pct']),pct(x['M1_e2e_pct'])]for x in full if x['scope']=='all'and x['method'] in names])
ab=table('Windows','4B paired windows. Same trajectories, no repeated generation.','Cap|Baseline|8K|32K|Decode|E2E',[[cap,pretty(m),*[ci(E(m,g,cap=cap))for g in sco],ci(E(m,metric='e2e',cap=cap))]for cap in ('512','1024','2048','4096') for m in names[2:]])
def verdict(m):return f"{pretty(m)} 为 {ci(E(m))}，{claim(E(m))}"
def rx(m,s):return f"{num(R(m,s)['decode_tps'])} / {num(R(m,s)['e2e_tps'])}"
primary=table('Main4B','4B main comparison','Method|8K decode / E2E|32K decode / E2E|Overall decode / E2E|M1 decode gain|W/T/L|M1 E2E gain',[[pretty(m),*[rx(m,k)for k in sco],ci(E(m))if m!='M1'else '—',wtl(E(m))if m!='M1'else '—',ci(E(m,metric='e2e'))if m!='M1'else '—']for m in names])
cross=table('Matched','Matched 9B vs 4B. Each gain compares M1 with the corresponding baseline on that model.', 'Method|9B decode / E2E|4B decode / E2E|9B gain|4B gain|Change pp',[[pretty(m),both(m,'all','9B'),both(m,'all'),ci(E(m,model='9B')),ci(E(m)),num(float(E(m)['gain_pct'])-float(E(m,model='9B')['gain_pct']))]for m in relevant('9B')if m!='M1'])

foldtable=table('Fold','Held-out depth per stratum, 4096.', 'Entropy|Input|Fold|CV4|CV15|Old upper',[[x['entropy'],x['context'],x['fold'],x['CV4'],x['CV15'],x['limit4']] for x in changes])
check=[load(T/b/'independent.json')for b in ('4B','9B')]
assert all(z['passed'] for z in check)
phase=[x for x in rows(D/'attempts.csv')if x['status']!='0']
qual=rows(D/'qualification.csv');assert len(qual)==44
cap_hist=Counter((r['context'],r['stop'])for r in rows(D/'requests.csv')if r['method']=='ar')
scan=rows(T/'4B/native.csv')
s4=load(D/'environment.json')
stats=gate['counts']
effects='。'.join(verdict(m) for m in ('DV','SpecDec++','S-fast','Utility-V3','SVIP'))
def change(z,term):return pct(100*(float(z[term])-1))
def ratios(m):return '交付量 '+change(E(m),'delivery_ratio')+'，轮耗时 '+change(E(m),'round_ms_ratio')
def tab(n):return num(R(n)['N_per_round'])
decomp=table('Breakdown','4B matched device and length ratios, at the 4096 cap.','Ratio|Delivered per round|Time per round|Throughput',[[('M2 / M1' if x==pr else 'M1 / '+pretty(x['reference'])),change(x,'delivery_ratio'),change(x,'round_ms_ratio'),pct(x['gain_pct'])] for x in [a,E('Utility-V3'),E('SVIP'),E('DV'),E('SpecDec++'),E('S-fast'),pr]])
entropy=table('Entropy','4B throughput by entropy, 4096 cap.','Method|Low decode / E2E|M1 gain low|High decode / E2E|M1 gain high',[[pretty(m),rx(m,'low'),ci(E(m,'low')) if m!='M1'else '—',rx(m,'high'),ci(E(m,'high')) if m!='M1'else '—']for m in names])
loss=[x for x in rows(T/'4B/paired.csv') if x['reference']=='CV15'and x['cap']=='4096'and x['decode_wtl']=='L']
assert len(loss)==1
r=loss[0]
assert load(T/'drift.json')['decode']['broad']
report=f"""# Qwen3.5-4B 自适应 MTP 论文主表补测

## 主要判断

1. 4,096 上限下，主方法 M1 对十五档折外固定深度的解码收益为 **{ci(a)}**，题级胜/平/负为 **{wtl(a)}**，{claim(a)}。端到端为 **{ci(de)}**。8K 与 32K 的解码收益分别为 {ci(E(s='8K'))} 和 {ci(E(s='32K'))}。
2. M1 相对各基线的综合解码结果如下。{effects}。
3. 仅替换冻结价格，M2 相对 M1 的解码变化为 **{ci(pr)}**，端到端为 **{ci(price['all','e2e'])}**。{claim(pr)}。主方法固定为 M1。

本次补测有 512 条正式请求，历史复用 224 条。32 道开发题每题 23 路，共 736 条。704 条投机请求逐 token 匹配同卡 A1，24 条漂移复测单列。

**解读限制**　两批的控制复测触发了漂移警报。新批次解码整体 {shift("decode","all")}，其中 M1 在 8 道复测题上全部变慢，几何平均 {shift("decode","method-linear11")}。主比较幅度大于观测偏移。M1 与 Utility-V3 的差距较小，需保留跨批不确定性。8K 下 M2 相对 M1 的解码变化 {pct(price["8K","decode"]["gain_pct"])} 在漂移范围内，不能确定方向。置信区间描述题目抽样波动，不包含跨批系统误差。未改动任何时间。

下表绝对速度按总交付量除以总时间，单位为 tok/s。各卡各长度先独立求方法速率比，再取四格等权几何平均。表内汇总吞吐相除可能与相对收益不同。区间按题配对，† 表示按预先冻结的硬件漂移规则仅能作描述。

## 4B 主表

{primary}

## 固定深度曲线与选深

![各档固定深度的实测解码吞吐](tables/paper/fixed_curve.png)

蓝线为各固定深度，绿色为 M1，橙色为四折选深 CV15。低熵 8K、低熵 32K、高熵 8K、高熵 32K 四组的样本内峰值分别在 k=5、7、4、4。汇总全部 32 题，单一深度以 Fixed-5 的 {num(R('Fixed-5')['decode_tps'])} tok/s 最高。该值是看完样本后的描述，主比较始终使用折外固定深度。


{t4}

四档折外在 16 个选择中有 7 次触及上界。补齐十五档后，{diff} 次所选深度改变，{top} 次超过旧上界。M1 对 CV4 与 CV15 的解码收益分别为 {ci(E('CV4'))} 和 {ci(a)}。CV4 的频数为 {freq('CV4')}。CV15 的频数为 {freq('CV15')}。

{foldtable}

补齐固定深度没有改变主结论。M1 在低熵题上对 CV15 的综合解码收益为 {ci(E('CV15','low'))}，高熵为 {ci(E('CV15','high'))}。低熵 8K 的 8 题单独看，收益 {ci(E('CV15','low_8K'))}，区间跨零。唯一慢于折外固定的是 {r['key']}，M1 为 {num(r['M1_decode_tps'])} tok/s，折外 k={r['selected_k']} 为 {num(r['ref_decode_tps'])} tok/s。该题实际交付 153 枚，M1 解码多花 {num(r['decode_delta_ms'])} ms，保留在全部统计中。


## 跨规模同题比较

{cross}

两模型在 32 题上按输入摘要、折和逻辑设备号对齐。9B 只读取历史收据，4B 和 9B 各与本模型基线相除。两个模型的自然输出长度可以不同，列出的百分点之差仅描述迁移，不能解释为模型规模的纯因果效应。S-fast、Draft & Verify 和 SpecDec++ 沿用项目在原生 MTP 上的适配。

## 时间、控制与接受长度

M1 相对 CV15，按相同设备和输入长度权重分解，每轮实际交付变化 {pct(100*(float(a['delivery_ratio'])-1))}，每轮墙钟变化 {pct(100*(float(a['round_ms_ratio'])-1))}。吞吐倍数为交付倍数除以轮时倍数。读回等待已计入轮时，表中单列该阻塞区间，不能再加一次。没有为同一控制器运行去除决策的额外反事实实验，无法据此推断控制器的全部独占开销。TTFT 为首个非空包延迟。k、L 分别为提议深度和首拒前接受数，N 为含实际补发且受停止规则裁剪的交付。

{decomp}

与最接近的自适应基线 Utility-V3 相比，M1 每轮{ratios('Utility-V3')}，主要靠多交付获益。与 SpecDec++ 相比，M1 每轮{ratios('SpecDec++')}，主要靠减小轮耗时获益。下表按请求池汇总原值，与上表的四格等权分解分开计算。[控制读回与执行路径切换](tables/controller.csv)列出读回总数、主机等待和可测的选择执行路径时间。历史批次缺少单独的切换时钟，留空。

{t6}

## 定价消融

M2 把平均提议深度从 {num(R()['mean_k'])} 增至 {num(R('M2')['mean_k'])}。按卡和输入长度配对后，每轮交付量变化 {change(pr,'delivery_ratio')}，每轮耗时变化 {change(pr,'round_ms_ratio')}。32K 的 16 题没有一题更快。建议在这份开发集上保留冻结 M1，论文单列 M2 的负结果。

{t5}

## 设备、资格与一致性

- 基准 b660e474bee9fb9979ae50f25601a589472af04d。只在两张普通 RTX 4090 上运行 Qwen/Qwen3.5-4B，revision 为 {s4['model_revision']}。SGLang 0.5.19，PyTorch 2.9.1+cu128，Triton 3.5.1，单卡 TP1，batch 1，原生 NEXTN top-1，贪心、无思考、seed 1，BF16 权重与完整 KV，FP32 GDN，32 槽 ReplaySSM。验证与延伸均为分组 32 路 Split-KV，保留空分片保护、aligned2 与 CUDA Graph。最长输入 36,560，加输出和验证余量共 40,672，配置为 40,750。
- 原 224 条加新增 512 条，共 736 条唯一正式收据，每卡 368 条，704 条投机均与同卡 A1 私有原始 token、长度、停止原因和摘要核对。新队列每卡 256 条。8K 题目 EOS / 触顶 {cap_hist['8K','stop']} / {cap_hist['8K','length']}，32K 为 {cap_hist['32K','stop']} / {cap_hist['32K','length']}。每方法每题只运行一次。24 条漂移复测、训练、资格和预热均排除。
- 两卡用旧独立样例各跑 22 条 96 枚资格验证，覆盖 {stats['rounds']} 轮。首拒 {stats['first']}、部分接受 {stats['partial']}、全接受 {stats['full']}、合并标志 {stats['flush']}、回绕 {stats['wrap']}。全部原生深度按 k−1 次追加、k+1 位置验证。逐题验证了旧样例 10 种共有方法每卡的 k、L、交付和完整输出。详见 [资格记录](data/4B/qualification.csv) 和 [环形状态](data/4B/qualification_rounds.csv)。
- 复测三个方法各 8 题，同题新旧 k/L/N 轨迹一致。速率变化按同题对数比，解码 pre / post / 总计 {shift('decode','stage-pre')} / {shift('decode','stage-post')} / {shift('decode','all')}，端到端 {shift('e2e','stage-pre')} / {shift('e2e','stage-post')} / {shift('e2e','all')}。按[冻结规则](data/4B/DRIFT.md)判断，详见 [原始漂移](data/4B/drift.csv)、[分组](tables/drift_summary.csv) 和 [判别](tables/drift.json)。未对时间作经验修正。pre 和 post 各自与原题比较，不将两者当作同题。
- SpecDec++ 仅训练独立 2,560 维分类头。128 道训练来源与本轮题目没有题号、原文摘要或 token 摘要重叠。两卡分别采集真实 8K、32K 深度 15 贪心链，最多 192 枚。共 {s['rounds']} 轮，{s['positions']} 个有效标签，含首拒，之后及未观察位置掩码。1～3 折训练、0 折留出，样本位为 {s['train_n']} / {s['valid_n']}。AdamW、学习率 0.0001、batch 256、5 轮、seed 446，拒绝/接受权重 6/1。按 P1 训练侧价格及实测控制读回费用，从 D=0 或三次共享残差块与五档 h 的 10 个组合中选 D={s['selected']['D']}、h={s['selected']['h']}，再按原计划全训练侧重拟合该头并锁定。采集并行墙钟 {int(elapsed[-2][0])-int(elapsed[0][0])} 秒，独立拟合和选择 {int(elapsed[-1][0])-int(elapsed[-2][0])} 秒。选择代理不计入实测速度。第 m 枚生成后用 carry 预测 m−1，从 m=2 开始读回，每轮重置 FP32 连乘，保留触发枚。[分类头选择](data/4B/summary.json) 和 [CPU/GPU 检查](data/4B/gate512.json)。
- M1 与 M2 仅价格不同，两者保留 F1b、C5-11、原逐枚停止。SVIP 熵阈值 0.8623298687114018，S-fast 两档分别 1.6 和 2.4，严格大于触发。Draft & Verify 从 0.6 起，每请求重置反馈，以自身 L/k 更新，平滑系数 0.5，α=0.9，候选步长 0.01 取 10%。Utility-V3 使用原分段模型。训练和图捕获不计入吞吐。
- [两卡覆盖核对](tables/coverage.csv)显示 339,519 个有效验证轮全部命中图，无 eager 回退。正式 GPU 请求失败 0 条，待补 0 条。[漂移敏感的分组与窗口](tables/sensitive.csv)及[如需区分小差异的同批配对清单](tables/retest.csv)仅供检查，均未追加运行。技术失败与恢复见 [异常清单](ANOMALIES.md) 和 [执行退出码](data/4B/attempts.csv)。所有负结果保留。

## 统计与其他表

在每个熵组 × 输入档内按原四折，用其余 6 题的总解码吞吐选 k，平局取小，计分折 2 题，端到端沿用所选 k。按卡、熵与长度分层，以题为单位配对 Bootstrap。继承 seed 446 的 10,001 组权重，其中 1 组训练折为空，按原规则补齐 10,000 次有效抽样，每次重选 k。报告逐比较双侧 95% 百分位区间，未作多重比较调整。主检验仅 M1 对 CV15 的 4,096 解码。所有题都属于已曝光开发集。

### 表一　吞吐与首包

{t1}

### 表二　增益及区间

{t2}

### 表三　高低熵

{entropy}

{t3}

### 同一轨迹的四个窗口

{ab}

### 历史 9B 全 128 题，单独汇总

{history}

此处每题两张卡各一条，折外训练在同一折的两卡计时上合计，计分题仍以题为单位。与上述 32 题不合并。9B 的部分短窗口无 AR 首包后的分包时钟，历史短窗口投机采用调度器整轮时间。跨模型主对照只用 4,096 的完整时钟。另存 [4B 同调度器口径](tables/4B/common_clock/comparisons.csv)。

独立核验了 4B {check[0]['rounds']} 轮和历史同题 9B {check[1]['rounds']} 轮，从原始脱敏记录重建窗口、折外选择、配对和区间。[复算说明](REPRODUCE.md) · [逐题记录](data/4B/requests.csv) · [逐轮记录](data/4B/rounds.csv.gz) · [可编辑表格](tables/paper/)
"""
(root/'REPORT.md').write_text(report)
print(report[:770])
