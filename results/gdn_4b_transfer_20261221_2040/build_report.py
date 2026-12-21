"""Render the Chinese report as a portable Markdown file and self-contained HTML."""
from pathlib import Path
import html,json,csv,math,base64,sys
from statistics import fmean as avg
home=Path(__file__).resolve().parent
def get(f):return json.loads((home/f).read_bytes())
def read(k):return list(csv.DictReader((home/(k+'.csv')).open(encoding='utf-8-sig')))
def f(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):+.3f}%'
def perc(x):return f'{float(x):.3f}%'
def lin(x):return f'{float(x)*100:.3f}%'
def group(k):return k.replace('low_speed','低熵 ').replace('high_speed','高熵 ').replace('speed','')+'K' if k!='all' else '合并'
def sub(rows,**kw):return [r for r in rows if all(r[k]==str(v)for k,v in kw.items())]
def one(rows,**kw):
 r,=sub(rows,**kw)
 return r
def render_chart():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import MaxNLocator
 fig,axes=plt.subplots(2,2,figsize=(12,6.5),constrained_layout=True,sharex=True)
 for ax,g in zip(axes.flat,G):
  s=sub(fix,group=g);kv=range(1,16);winner=info['champions'][g][0]
  for j,tag in enumerate(('gpu0_tps','gpu1_tps','geomean_tps')):
   a=[float(x[tag])for x in s[1:]]
   ax.plot(kv,a,label=['GPU 0','GPU 1','Geometric mean'][j],color=['#6ea9cb','#c0a66b','#123d54'][j],lw=[1.2,1.2,2.4][j],marker=['','','.'][j])
  ax.scatter(winner,a[winner-1],color='#c85428',zorder=5,s=40)
  ax.annotate('k='+str(winner),(winner,a[winner-1]),xytext=(5,6),textcoords='offset points',color='#b3441f',weight='bold')
  ax.set_title(g.replace('low_speed','Low entropy · ').replace('high_speed','High entropy · ')+'K',loc='left',fontsize=12)
  ax.set_xticks(list(kv));ax.set_ylabel('Decode tok/s');ax.margins(y=.18,x=.04);ax.grid(axis='y',alpha=.22)
  ax.spines[['top','right']].set_visible(False)
  ax.yaxis.set_major_locator(MaxNLocator(5))
 for ax in axes[1,:]:ax.set_xlabel('Proposed draft tokens per round')
 fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='outside upper center',frameon=False)
 fig.savefig(home/'depths.png',dpi=160);plt.close(fig)
G=['low_speed8','low_speed32','high_speed8','high_speed32']
B=['speed8','speed32']
fix=read('T1_fixed_depth')
if '--curve' in sys.argv:
 info={'champions':{g:[k]for g,k in get('data/champions.json').items()}}
 render_chart();sys.exit()
info=get('metrics.json');audit=get('correctness.json');man=get('manifest.json');price=man['price'];wins=info['champions']
ora=read('T3_oracle');ctrl=read('T4_controller');pred=read('T4_forecasts');ag=read('T5_adaptive');rat=read('T5_relative_pct');dist=read('T6_depth_distribution');old=read('T8_compare9');cells=info['cells'];rel=info['combined']
t2=read('T2_acceptance');t4=read('T4_cost')
if not (home/'depths.png').is_file():render_chart()
md=[];web=[]
def add(s,t=0):
 md.append('#'*t+' '+s if t else s)
 tag='h'+str(t) if t else 'p'
 web.append('<'+tag+'>'+html.escape(s)+'</'+tag+'>')
def table(header,rows):
 rows=[list(map(str,r))for r in rows];assert all(len(r)==len(header)for r in rows)
 def line(r):return '| '+' | '.join(r)+' |'
 md.append('\n'.join([line(header),line(['---']+['---:']*(len(header)-1))]+[line(r)for r in rows]))
 def tr(r,n):return '<tr>'+''.join(f'<{n}>{html.escape(c)}</{n}>'for c in r)+'</tr>'
 web.append('<div class="scroll"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(r,'td') for r in rows)+'</tbody></table></div>')
def ratio(i,b):return one(rat,gpu=i,group=b)
def method(i,b,m):return one(ag,gpu=i,group=b,method=m)
p='M2_Fixed_decode_tps';cmp='M2_M1_decode_tps'
bygpu=[float(ratio(i,'both')[p])for i in (0,1)]
net=rel[p];ok=min(bygpu)>0 and net>0
add('Qwen3.5-4B 的 C5-11 自适应投机解码迁移',1)
add('上海双 RTX 4090 · 每卡 TP1、batch 1 · 16 道已曝光开发题 · 2026-12-21')
add('先看换题复核',2)
add('① 初筛的最佳固定深度为'+ '、'.join(f'{group(g)} 选 {wins[g][0]} 枚' for g in G)+'。每个条件仅用两题，换题之后不重选。')
add('② 若每轮事后知道 15 种动作各自的耗时和交付量，同前缀的离线 Oracle 相对最佳固定深度可提升 '+ '、'.join(f"{group(b)} {pct(one(ora,group=b,depths='1-15')['vs_best_pct'])}" for b in B)+'。这两个数只衡量事后选深的空间。')
add(f"③ 重新校准的 M2 相对已冻结的分组最佳固定深度，纯解码 {pct(net)}，端到端 {pct(rel['M2_Fixed_end_tps'])}。按同题两卡速率比几何平均，M2 在 {info['wins']}/8 道复核题上领先。")
add(f"④ GPU0 为 {pct(bygpu[0])}，GPU1 为 {pct(bygpu[1])}。"+('两卡方向一致。' if bygpu[0]*bygpu[1]>0 else '两卡没有一致的正向结果。'))
add(f"⑤ 直接迁移 M1 相对固定深度 {pct(rel['M1_Fixed_decode_tps'])}。M2 相对 M1 {pct(rel[cmp])}，本轮"+('重新校准更快。' if rel[cmp]>0 else '直接迁移更快。' if rel[cmp]<0 else '两者持平。'))
add('⑥ '+('建议锁定现有设置，进入独立复现实验。' if ok else '建议暂缓扩大实验，保留冻结的固定深度作为对照。')+'两卡重复测量仍只有 8 道独立复核题，这轮不能证明总体显著性或泛化能力。')
add('M1 保留 9B 的预测头和原价格，M2 只用 4B 初筛回放重新估计硬件价格。两者读取相同特征、使用相同停止规则。预先指定的主比较仍为 M2 对固定深度。')
add('换题实测与成本分解',2)
add('固定列按提示的长度、熵组取初筛锁定的 k。下表吞吐单位为 tok/s，组内先加总首包后交付 token 和秒数，再相除。综合结果等权汇总四个卡与长度组合的速率比。')
table(['卡','长度','普通 A1','固定','M1','M2','M1 / 固定','M2 / 固定','M2 / M1','M2 端到端 / 固定'],[[i,group(b),*[method(i,b,m)['decode_tps'] for m in ('A1','Fixed','M1','M2')],*[pct(ratio(i,b)[x]) for x in ('M1_Fixed_decode_tps',p,cmp,'M2_Fixed_end_tps')]]for i in (0,1)for b in B])
table(['卡','长度','方法','平均 k','接受 L','交付 N','ms/轮','验证轮数','TTFT 秒','端到端 tok/s'],[[x['gpu'],group(x['group']),x['method'],x.get('k')or '—',x.get('L')or '—',x.get('N')or '—',x.get('wall_ms')or '—',x.get('verified')or '—',f(float(x['ttft_ms'])/1000),x['end_tps']]for x in ag if x['gpu']!='both'])
cc=info['natural_decomposition']
add('为什么重新定价选得更深，却没有超过直接迁移',2)
table(['长度','比较','平均深度变化','每轮交付变化','每轮耗时变化','验证轮数变化','解码吞吐变化','端到端变化'],[[group(x['group']),x['method']+' / '+x['control'],*[pct(x[t+'_change_pct'])for t in ('k','N','wall_ms','verified','decode_tps','end_tps')]]for x in cc])
for b in B:
 x=one(cc,group=b,method='M2',control='M1')
 a,c=method(0,b,'M1'),method(0,b,'M2')
 add(f"{group(b)} 换成 M2 后，平均深度从 {a['k']} 增至 {c['k']} 枚。每卡验证轮数从 {int(a['verified']):,} 降到 {int(c['verified']):,}，但每轮平均多花 {x['additional_ms']:.3f} ms。每轮交付增加 {perc(x['N_change_pct'])}，低于轮耗时增加的 {perc(x['wall_ms_change_pct'])}，因此吞吐比 M1 低 {perc(-x['decode_tps_change_pct'])}。")
add('两种自适应相对固定策略，每轮增加的交付量都足以抵消单轮变慢。重新定价后继续加深的部分没有回本。两卡的四个长度组合均是 M1 领先 M2。建议保留直接迁移作为下次复现的候选，并继续单列预定主方法 M2，避免把事后选优当成预先验证。')
qq=read('T7_questions')
low,high=info['leave_one_prompt_out_range_pct']['omit_M2_fixed_pct']
add('复核题逐题对照',2)
table(['题号','条件','冻结 k','M1 / 固定','M2 / 固定','M2 / M1','去掉该题后 M2 / 固定'],[[v['key'],group(v['group']),v['fixed_depth'],*[pct(v[k])for k in ('m1_vs_fixed_pct','m2_vs_fixed_pct','m2_vs_m1_pct','omit_M2_fixed_pct')]]for v in qq])
add(f'前三列百分比按同一题两卡的配对速率比取几何平均。最后一列同时去掉两卡上的该题，再按原四个组合汇总，结果在 {pct(low)} 到 {pct(high)} 之间。该范围用于判断个别题对结果的影响，不是置信区间。')
add('两种自适应各有 7 题领先、1 题落后。高熵 8K 的 he-speed8-06 上，两者分别比固定深度慢 0.106% 和 0.602%。另一道高熵 8K 题只输出了 143 枚，不能用两题百分比的算术平均代替整档吞吐。')
add('初筛固定深度曲线',2)
table(['条件','冻结 k','GPU0','GPU1','几何均值','Fixed-3','普通 A1','相对 Fixed-3'],[[group(g),str(k),one(fix,group=g,method='fixed'+str(k))['gpu0_tps'],one(fix,group=g,method='fixed'+str(k))['gpu1_tps'],f(t),f(t3),f(ar),pct((t/t3-1)*100)]for g in G for k,t,t3,ar in [wins[g]]])
md.append('![4B 固定深度曲线](depths.png)')
web.append('<img alt="固定深度曲线" src="data:image/png;base64,'+base64.b64encode((home/'depths.png').read_bytes()).decode()+'">')
add('完整深度扫描共 128 条。每个条件两张卡各跑一道不同题，卡间差异同时包含题目差异。所有深度均调用对应的原生图，首枚由 prefill 或上轮草稿延伸产生，后续实际执行 k−1 步，目标验证 k+1 个位置。')


add('初筛中，低熵 32K 的 k=5 对 k=4 只高 0.083%，高熵 8K 的 k=2 对 k=3 只高 0.318%。两处都按预定规则冻结胜者，尚不能判断这些小差距能否稳定复现。')
add('同为 32K，低熵组从 k=1 增至 k=5 时，平均连续接受量从 0.877 增至 2.810 枚。高熵组只从 0.559 增至 0.889 枚。两组每轮都多花约 8 ms，高熵题多交付的 token 太少，覆盖不了额外耗时。')
add('同前缀上限与长链接受',2)
pp=audit['P2']
add(f"从 8 道初筛题取 {pp['anchors']} 个起点。每题取第 1 枚输出及之后三个等距目标位置，使用到达目标的首个完整在线轮次，实际位置见原始记录。每个分支独立恢复有效前缀页表、后缀、卷积、状态环和 MTP 种子。32 个起点均校验逻辑映射与有效状态，另对每题首个起点共 8 处计算完整前缀 KV 摘要。每个深度先预热再做三次交错墙钟计时，两端同步。离线主口径用三次均值，与原成本模型一致，另用中位数检查敏感性。")
table(['长度','动作集','起点','全域最佳 k','固定 tok/s','Oracle tok/s','相对最佳','中位时钟增益'],[[group(x['group']),x['depths'],x['anchors'],x['best_k'],x['best_tps'],x['oracle_tps'],pct(x['vs_best_pct']),pct(x['median_clock_sensitivity_pct'])]for x in ora if x['group'] in B+['all']])
add('每个长度单独求解总交付量除以总墙钟时间的最大值。使用比率迭代，逐起点最大化 N−rT 并更新 r，最后核验剩余超额为零。8K 限制到 8 枚仍能取得同样的离线最优值。32K 的 1～8 枚上限为 +40.105%，扩至 15 枚才到 +51.832%。上表的共同分母是该档 1～15 中的最佳固定策略，动作集内最佳固定值另存 T3。未来的接受长度与计时仅用于离线分析，在线没有这些信息。')
table(['长度','第 j 枚','连续命中','概率','已到 j−1 后命中','实际多交付','增量 ms'],[[group(a['group']),a['depth'],a['accepted']+'/'+a['n'],perc(a['unconditional_pct']),perc(a['conditional_pct']) if a['conditional_pct'] else '—',a['actual_delta_N'] or '—',one(t4,group=a['group'],k=a['depth'])['delta_ms'] or '—']for a in t2 if a['group'] in B and int(a['depth']) in [1,2,3,4,5,6,8,15]])
add(f"以 Fixed-15 的首拒前连续命中数计算生存率。{pp['chain_match']}/{pp['anchors']} 个起点的各深度候选与最长链相应前缀相同，{pp['accept_match']}/{pp['anchors']} 个的提交量符合 1+min(k,L15)。Oracle 和边际交付统计均使用各动作的实测提交。")
allocation=read('T4_allocation')
add('同前缀上的实际选择',2)
table(['长度','方法','交付总量','换价后改变 k','原生动作时钟 tok/s','计入控制 tok/s','相对同前缀最佳固定'],[[group(r['group']),r['method'],r['delivered'],r['changed']+'/'+r['n'] if r['method']=='M2' else '—',r['ideal_fixed_clock_tps'],r['segmented_online_tps'],pct(r['vs_best_fixed_online_pct'])]for r in allocation])
add('原生动作时钟按该控制器选中的 k，取 P2 同起点的原生固定图用时。计入控制一列取在线分段路径从提案到延伸的整轮时钟。仅对这 32 个独立恢复的回放点计算，两列都不代表换题后的连续生成速度。')
add('8K 重定价只改变 1 个动作，没有增加交付量，在线回放反而略慢。32K 改变 5 个动作，多交付 2 枚，在线回放略快。这也解释了为什么不能把全知 Oracle 的增益直接当成可部署收益。')
add('控制器、硬件价格与第 4～6 枚',2)
add('M1 沿用线上 linear11 的 F1b 逐枚置信度、标准化和生存预测。观测前 m 枚后，选取 1+累计生存概率−价格 最高的深度，同分选短。若当前最佳不超过 m+1，则按 11 规则锁定 m+1，最深 15。M2 只更新长度档的价格向量。')
add('原 9B 定价代码位于 20261216/gdn_mtp_v3_component_ablation/policy.py 的 price 函数，绑定核验见 20261217 组件选择工程的 sensitivity.py。先按深度计算同前缀平均整轮秒数，以 15 个均值拟合 c(k)=a+bk。ρ 取原始各固定深度总交付量除以总秒数的最大值。总价格是 ρc(k)，单位为等价 token。验证、回放和写回已计入时间。原 C5 没有独立控制费和切段费变量，因而只诊断这些成本，不再次加入价格。')
table(['长度','价格','ρ tok/s','截距 ms','每加一枚 ms','每枚价格','价格变化'],[[group(b),m,f(u['rho']),f(1000*u['intercept_s']),f(1000*u['slope_s']),f(u['marginal_tokens']),pct((u['marginal_tokens']/price[b]['M1']['marginal_tokens']-1)*100) if m=='M2' else '—']for b in B for m in ['M1','M2'] for u in [price[b][m]]])
table(['长度','枚次','首枚时预测','实测多交付','平均实测价格','预测覆盖线性价','覆盖逐点实测价','M2 实际选到'],[[group(v['group']),v['j'],f(v['p']),f(v['extra']),f(v['raw_measured']),lin(v['covers']),lin(v['raw_covered']),lin(v['chosen'])]for v in info['forecast']])
add('表中预测为只看首枚时对连续接受到第 j 枚的估计。逐点实测价是 ρ 乘相邻深度的墙钟差，可能受测量噪声影响。预估超过单步价格仅表示该步具备边际价值。实际控制器会更新特征、检查累计效用并提前锁定，覆盖比例不等于实际选到的比例。T4_forecasts 另列实际走到 j−1 后的条件样本。')
add('8K 的第 4～6 枚平均预测均高于线性边际价格。但在固定起点上，只有第 4 枚的平均实际追加交付量超过实测成本。32K 的第 4、5 枚实际都多交付 0.250 枚，恰好在成本附近，第 6 枚只有 0.188 枚。每档只有 16 个起点，单个命中就能改变 0.0625 枚。')
table(['长度','策略','平均 k','交付/轮','预定分段 ms','在线 ms','控制增量 ms','占比','特征和打分 GPU ms','读回等待 ms'],[[group(x['group']),x['method'],x['k'],x['n'],x['segment_ms'],x['online_ms'],x['ctrl_ms'],perc(x['ctrl_pct']),x['event_ctrl_ms'],x['sync_wait_ms']]for x in ctrl])
add(f"相同起点上，M2 相比 M1 改变了 {audit['controller']['changed_k']}/{pp['anchors']} 个动作。控制增量用相同 k、候选和分段方式下，真实在线墙钟减去预定分段回放墙钟。主机等待可包含早先发出的 GPU 工作，不能与 GPU 分项相加。另保留不读回的设备打分和一次提案回放对照。")
table(['长度','深度','墙钟 ms','提案 ms','验证含提交 ms','其中目标前向','其中提交','延伸 ms'],[[group(x['group']),x['k'],x['mean_ms'],x['draft_ms'],x['target_incl_ms'],x['target_forward_ms'],x['commit_ms'],x['extend_ms']]for x in t4 if x['group'] in B and int(x['k'])in (1,3,5,8,15)])
add('分项采用单独的 CUDA Event 回放，验证总时间包含目标前向、采样和提交。状态边界合并包含在 ReplaySSM 前向中，提交列仅统计 commit_mamba_states_after_verify。墙钟包括主机调度，不能通过分项相加复原。')
add('从 k=3 增至 k=15，8K 的提案多花 20.244 ms，目标验证含提交只多花 0.663 ms。32K 两项分别多花 23.629 和 0.789 ms。增加深度时，串行起草是主要新增开销。')
add('两个输入档的 M2 都放宽了多猜一枚的成本门槛，但固定深度的整轮价格没有单列每多做一次判断的开销。预定分段对照测得额外开销只占约 1%，不能将整段主机等待全部归给控制器。预测偏差、额外起草和在线开销会一起影响结果，本轮不能把 M2 的损失归给其中一项。')
add('每轮实际选择的深度',2)
table(['来源','长度','方法','轮数','平均 k','≥4','≥6','≥8'],[['同前缀'if v['phase']=='prefix'else '自然',group(v['group']),v['method'],v['n'],v['mean_k'],perc(v['ge4_pct']),perc(v['ge6_pct']),perc(v['ge8_pct'])]for v in dist if v['group'] in B and v['method']in ('M1','M2','Oracle 1-15')])
table(['来源','长度','方法']+[str(i) for i in range(1,16)],[[('回放' if v['phase']=='prefix'else '自然'),group(v['group']),v['method']]+[v['k'+str(i)]for i in range(1,16)] for v in dist if v['group']in B and v['method']in ('M1','M2','Oracle 1-15')])
add('选深表给出真实计数。同前缀的起点来自初筛题，自然生成来自复核题，不应相减估算在线损失。')


add('与 9B 的历史对照',2)
table(['模型','长度','方法','完整轮','平均 k','平均接受 L','≥4','≥6','≥8','每轮读回'],[[x['model'],group(x['band']),x['method'],x['rounds'],x['k'],x['L'],perc(x['ge4']),perc(x['ge6']),perc(x['ge8']),x['reads']]for x in old])
add('9B 历史记录使用已有 P1 的相同题号和设备序号。固定 15 枚取初筛题最多前 512 枚，linear11 取复核题最多前 1,024 枚，两边均只保留交付量等于接受量加一的完整轮次，排除触顶或 EOS 裁掉补发的轮次。两种模型的目标权重和自然生成文本不同，这些数据只能描述接受长度变化。')
stage9=read('data/9b_stages')
def v9(b,m,c):
 x=[r for r in stage9 if r['cell'].endswith(' '+group(b)) and r['method']==m]
 assert len(x)==2
 return sum(float(v[c])*int(v['rounds']) for v in x)/sum(int(v['rounds']) for v in x)
table(['长度','k=3 验证 9B','k=3 验证 4B','k=15 验证 9B','k=15 验证 4B','M1 控制 GPU 9B','M1 控制 GPU 4B'],[[group(b),f(v9(b,'Fixed-3','verify_ms')),one(t4,group=b,k=3)['target_incl_ms'],f(v9(b,'Fixed-15','verify_ms')),one(t4,group=b,k=15)['target_incl_ms'],f(v9(b,'C5-11','ctrl_gpu_ms')),one(ctrl,group=b,method='M1')['event_ctrl_ms']]for b in B])
add('单位为 ms/轮。9B 的 T7_stages 分项来自历史诊断，按原轮数加权。4B 为本轮同前缀计时。两次采样点和控制深度不完全对应，因此不把表中差值当成同一批次的因果加速比。控制 GPU 列只含特征与打分，额外墙钟对照只在 4B 实测。')
for b in B:
 x,y=[one(old,model=m,band=b,method='fixed15')for m in ['9B','4B']]
 add(f"{group(b)} 同样提议 15 枚时，9B 平均接受 {x['L']} 枚，4B 平均接受 {y['L']} 枚。接受到至少 6 枚的比例从 {perc(x['ge6'])} 变为 {perc(y['ge6'])}。")
for b in B:
 v=one(dist,group=b,method='M2',phase='natural')
 sts=[j for j in range(1,16)if int(v['k'+str(j)])]
 mode=max(sts,key=lambda j:int(v['k'+str(j)]))
 fr=100*int(v['k'+str(mode)])/int(v['n'])
 add(f"{group(b)} 的 M2 自然生成选择了 {len(sts)} 种深度，最短 {min(sts)} 枚，最长 {max(sts)} 枚。最常见的是 {mode} 枚，占 {perc(fr)}。选到 4 枚或更长的比例为 {perc(v['ge4_pct'])}。")
add('4B 的验证耗时明显低于历史 9B 记录。M1 的控制 GPU 耗时则在两个长度档都更高。4B 仍会选长链，且本轮出现过选到 15 枚的轮次，但在 32K 下对 2～3 枚的偏好更强。')
add('正确性与复现范围',2)
n=audit['natural'];split=audit['split_kv'];c=get('data/p0.json')['counts']
add(f"正式自然生成 {n['requests']} 条，其中 {n['ar'] if 'ar' in n else 24} 条普通参考。其余 {n['comparisons']} 条均与相同物理卡、同一输入的 A1 在 token、长度、终止原因上完全一致。复核中跨卡输出相同 {audit['cross_gpu']['same']}/{audit['cross_gpu']['pairs']} 个题目与方法组合。初筛与复核分别有 {audit['screen']['eos']}、{audit['confirm']['eos']} 条自然 EOS。其余均到达输出上限。")
add(f"P0 的 10 条投机短测对应 {c['total']} 轮，首拒 {c['first']}，部分接受 {c['partial']}，全接受 {c['full']}，状态合并 {c['flush']}，环绕 {c['wrap']}。真实控制器另与 CPU 逐项核对了 {c['checks']} 次动作。目标返回后直接核对全词表 argmax、提交游标、候选拒绝、后缀排除和环形位置。")
add(f"发现并隔离的两个部署问题分别是旧目录的分折文件未随副本复制，以及草稿池尚未建好时读取 dtype。两者均在计时前修正。另有一次 256-token 短预热在 Fixed-15 出现非有限 logits。旧分片对某一查询没有合法键时，局部最大值为负无穷，直接相减会产生未定义值。对空分片只替换指数计算的基准值，保留零权重和原归并范围。")
add(f"相同 Q/K/V 的独立实卡校验共 {split['cases']} 组，历史 274、宽度 16 复现 {split['old_nonfinite_rows']} 行非有限值。修复后为 0，原先有限的分量完全一致。与 FP32 稠密参考相比，最大相对 L2 为 {split['maximum_relative_L2']:.6f}。全部正式数据使用修复后的隔离副本。")
add('保留原始文本，恢复模板裁剪的首尾空白后逐题核对原文摘要。4B 模板重新编码后，16 条输入 token 序列与历史缓存逐项相符。8K 实际为 8,144～9,056 枚，32K 为 32,605～35,340 枚。')
add('使用官方 Qwen3.5-4B，revision '+man['model']['revision']+'。两片权重的 SHA-256 与官方仓库一致。隐藏维 2,560，24 个 GDN 层、8 个全注意力层，16 个 K 头、32 个 V 头，递归头维 128。embedding 与输出头共享，原生 MTP 的 15 项参数逐项比对加载值。')
add('SGLang 0.5.19，BF16 权重和全历史 KV，FP32 递归检查点，32 槽 ReplaySSM，目标验证和草稿延伸各 32 路 Split-KV，CUDA Graph，NEXTN top-1，非思考贪心，seed 1。普通解码是单位置路径。先后用两卡分别运行固定模板，再在复核中反转题序与方法序。A1 与投机需分开建引擎，GPU0 先 A1、GPU1 后 A1。投机三组按题轮换顺序。')
add('每轮平均交付量为首枚之后的实际交付量除以有交付的验证轮数，末轮按结束规则裁剪。平均接受量取引擎记录的连续接受枚数，末轮裁剪前后可能不同。TTFT 从请求提交计至第一个非空包。显存峰值取每请求 PyTorch 分配量与保留量，另留引擎级监控峰值。各表三位小数，复算用未舍入原始量。')
add('部署收据共 22 份，其中 5 次早期预检未完成，1 次同批预检被修复后的双卡重测替代。最终采用 16 个引擎运行记录，计划内请求没有缺测。启动命令、退出码及总耗时见 data/ledger.json。')
add('完整逐题配对见 T7_paired.csv，明细见 data/，运行与复算入口见 README.md。本轮未使用独立留出题，未重训、未搜索新策略、未启动扩大实验。公开归档不含模型权重或原始输入输出。')
(home/'REPORT.md').write_text('\n\n'.join(md)+'\n')
css="""body{background:#f4f6f6;color:#1c303e;font:16px/1.78 system-ui,'PingFang SC',sans-serif;margin:0}main{max-width:1060px;margin:0 auto;background:white;padding:3% 5%}h1{font-size:2rem;line-height:1.4;border-top:6px solid #206968;padding-top:22px}h1+p{color:#496579;font-size:.94rem}h2{margin-top:2em;border-bottom:1px solid #9bbeba;color:#105c5d}table{width:100%;font:14px/1.55 system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid #e1e9ee}th:first-child,td:first-child{text-align:left}th{background:#173e52;color:#fff}tr:nth-child(even){background:#f4f8f8}.scroll{overflow:auto;margin:20px 0}img{max-width:100%}@media print{main{padding:0}body{font-size:12px}table{font-size:9px}th,td{padding:4px}h2{break-after:avoid}tr{break-inside:avoid}.scroll{overflow:visible}}"""
(home/'REPORT.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen3.5-4B · C5-11 双卡复核</title><style>'+css+'</style><main>'+''.join(web)+'</main></html>')
