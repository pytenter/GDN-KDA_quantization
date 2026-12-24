"""Generate an offline, anonymized two-phase release only after the private audits."""
import sys,os,csv,shutil,subprocess,gzip,math,zipfile,datetime as dt,difflib,html,tempfile,collections
from pathlib import Path
from plan import *
root=Path(sys.argv[1]).resolve()
kit=root/'kit';site=root/'site'
os.umask(0o077)
lock=verify_lock(root); ks=lock['k']
for phase in ['P1','P2']:
 d=phase_dir(root,phase)
 validate_run(d,phase)
 independent_ok(d)
out=root/'release'
out.mkdir(exist_ok=True)
def copy(f,g):
 g.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(f,g)
def table(name,rows):
 put(out/(name+'.csv'),csvbytes(rows))
def c(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):+.3f}%'
def ci(e,lo='lo95',hi='hi95'):
 return f"{pct(e['gain_pct'])} [{float(e[lo]):+.3f}, {float(e[hi]):+.3f}]"
def names(a):return {'ar':'AR','BestFixed':'Best Fixed','specpp':'SpecDec++','svip-tuned':'SVIP','svip-h16':'S-fast','dv':'Draft & Verify','linearTau11':'TAU40','v3':'Utility-V3'}.get(a,a)
def task(ds):return {'GSM':'GSM8K','MT':'MT-Bench','HE':'HumanEval'}[ds]
def verdict(e,lo='lo95',hi='hi95'):
 return '正收益' if float(e[lo])>0 else '退化' if float(e[hi])<0 else '尚未确认'
def load(phase,file):return csvread(phase_dir(root,phase)/'stats'/file)
def keyrows(rows,key):
 d={tuple(r[k] for k in key.split()):r for r in rows};assert len(d)==len(rows);return d
def caption(s):return '\n## '+s+'\n'
def md(head,rows):
 return '\n'.join(['| '+' | '.join(head)+' |','|'+ '|'.join(['---']+['---:']*(len(head)-1))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def svg(filename,title,series,mode):
 w,h=930,700
 lines=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#18304a">']
 def txt(x,y,t,size=13,anchor='start',color='#18304a'):
  lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{html.escape(str(t))}</text>')
 txt(20,30,title,21)
 for idx,(label,vals,highlight) in enumerate(series):
  x=55+idx%2*458;y=90+(idx//2)*200
  high=max(max(vals)*1.08,0.01)
  low=min(vals)*.93 if mode=='line' else 0
  txt(x,y-24,label,15)
  for j in range(4):
   ty=y+41*j
   lines.append(f'<path d="M{x} {ty}h383" stroke="#d8e0e6"/>')
   txt(x-5,ty+4,f'{high-(high-low)*j/3:.1f}',11,'end')
  pts=[]
  for i,v in enumerate(vals):
   xx=x+13+25.4*i;yy=y+123-123*(v-low)/(high-low)
   pts.append(f'{xx:.3f},{yy:.3f}')
   txt(xx,y+142,str(i+1),11,'middle')
   color='#ad5019' if highlight==i+1 else '#086c78'
   if mode=='line':lines.append(f'<circle cx="{xx}" cy="{yy}" r="{5 if highlight==i+1 else 3}" fill="{color}"/>')
   else:lines.append(f'<rect x="{xx-9}" y="{yy}" width="18" height="{max(0,y+123-yy)}" fill="{color}"/>')
  if mode=='line':lines.append('<polyline points="'+' '.join(pts)+'" fill="none" stroke="#086c78" stroke-width="1.6"/>')
 txt(465,683,'Draft depth k  |  orange marks the P1 selection',14,'middle')
 (out/filename).write_text('\n'.join(lines+['</g></svg>']))
for f in ['design.json','fixed.lock.json','controller.json']:
 copy(root/f,out/f)
for name in ['score.py','plan.py','recheck.py','site_run.py','selftest.py','run_all.sh']:
 copy(kit/name,out/'src'/name)
for name in ['recompute.py','bridge.patch','report.py','report.sh','monitor.py']:
 copy(site/name,out/'src'/name)
copy(site/'history.json',out/'history_scope.json')
clocks=[]; anomalies=[]; counts=[]; distrib=[]; models=[]; order=[]; summaries={}
for phase in ['P1','P2']:
 d=phase_dir(root,phase); b=out/phase
 for f in ['queue.json','selection.csv','jobs.csv','gpu0.csv','gpu1.csv','audit_raw.json','independent.json','checks/qualification.json','public/rounds.csv.gz','public/packets.csv.gz','public/environment.json']:
  copy(d/f,b/f)
 for f in (d/'stats').iterdir():
  if f.is_file():copy(f,b/'stats'/f.name)
 pr=read(d/'protocol.json')
 clean={k:pr[k] for k in ['base','origin','runtime','python','path','sampler','stats','base_script','run_id']}
 clean['models']={m:{k:v for k,v in val.items() if k!='mtp'}|{'mtp_sha256':sha(dump(val['mtp']))} for m,val in pr['models'].items()}
 clean['protocol_sha256']=filehash(d/'protocol.json')
 clean['code']=read(d/'checks/runner.json')
 clean['bridge']=read(d/'checks/site.json')
 put(b/'environment_digest.json',clean)
 patch=[]
 for f in clean['bridge']['scripts']:
  patch+=list(difflib.unified_diff((root/'pilot'/f).read_text().splitlines(True),(d/f).read_text().splitlines(True),fromfile='pilot/'+f,tofile=phase+'/'+f))
 (b/'deployment.patch').write_text(''.join(patch))
 audit=read(d/'audit_raw.json')
 counts.append([phase,audit['physical'],audit['counts']['A1'],audit['physical']-audit['counts']['A1'],audit['counts']['second_turn'],audit['counts']['packets'],audit['counts']['rounds']])
 raw=[]
 for g in (0,1):
  rr=csvread(d/f'gpu{g}.csv');raw+=rr
  assert [int(r['card_sequence']) for r in rr]==list(range(1,len(rr)+1))
  for evt in (d/'ops'/f'worker{g}.jsonl').read_text().splitlines():
   e=json.loads(evt)
   if e.get('rc') or e.get('resume'):anomalies.append(dict(phase=phase,gpu=g,kind=e['event'],model=e['model'],tag=e['tag'],rc=e.get('rc'),resumed=e.get('resume')))
  for m in MODELS:
   for ds in TASKS:
    group=[x for x in rr if x['model']==m and x['dataset']==ds and x['stage']=='SD']
    for a in sorted({x['method'] for x in group}):
     slots=collections.Counter(int(x['slot']) for x in group if x['method']==a)
     assert set(slots)==set(range(1,len(ROLES[phase]))) and set(slots.values())<=({1} if phase=='P1' else {9,10})
     order.append(dict(phase=phase,gpu=g,model=m,dataset=ds,method=a,hist=' '.join(str(slots[i]) for i in sorted(slots))))
 summaries[phase]=raw
 for m in MODELS:
  for ds in TASKS:
   for a in ROLES[phase]:
    arm='fixed'+str(ks[m][ds]) if a=='BestFixed' else a
    rows=[x for x in raw if x['model']==m and x['dataset']==ds and x['method']==arm]
    assert len(rows)==(32 if phase=='P1' else 128)
    def total(k):return sum(int(r[k]) for r in rows)
    t=sum(float(x['decode_seconds']) for x in rows)
    stats=dict(phase=phase,model=m,dataset=ds,arm=a,physical=arm,requests=len(rows),decode_n=total('decode_tokens'),decode_s=t,stops=sum(x['stop']=='stop' for x in rows),capped=sum(x['stop']=='length' for x in rows),min_input=min(int(x['input_tokens']) for x in rows),max_input=max(int(x['input_tokens']) for x in rows),checks=sum(x['ids_equal']=='1' for x in rows))
    if a!='ar':
     nr=total('rounds')
     hist=[sum(int(x['depth_hist'].split()[j]) for x in rows) for j in range(15)]
     assert sum(hist)==nr
     for i,n in enumerate(hist,1):distrib.append(dict(phase=phase,model=m,dataset=ds,arm=a,k=i,rounds=n,pct=100*n/nr))
     stats.update(rounds=nr,verified=total('verify_count'),non_emitting=total('non_emitting'),avg_k=total('proposed')/nr,avg_L=total('accepted')/nr,delivered_per_round=total('decode_tokens')/nr,ms_round=1000*t/nr,decisions_per_round=total('decisions')/nr,wait_us_round=total('sync_ns')/nr/1000,switch_us_round=total('switch_ns')/nr/1000,plus_one=total('one_more'))
    models.append(stats)
table('order',order);table('depth_distribution',distrib)
allfields=list(dict.fromkeys(k for x in models for k in x))
table('mechanism',[dict.fromkeys(allfields,'')|x for x in models])
assert len(set(r['raw_sha'] for x in summaries.values() for r in x))==9408
rank=load('P1','depth.csv')
p1=keyrows(load('P1','rates.csv'),'model dataset arm')
p2=keyrows(load('P2','rates.csv'),'model dataset arm')
ef=keyrows(load('P2','effects.csv'),'model dataset metric baseline')
avg=keyrows(load('P2','average.csv'),'model metric baseline')
pairs=[(m,ds) for m in MODELS for ds in TASKS]
dec=[];selected=[];lines1=[];lines2=[];primary=[];cuts=[];dist=[]
for m,ds in pairs:
 k=ks[m][ds];z=[x for x in rank if (x['model'],x['dataset'])==(m,ds)]
 x,y=z[:2]
 assert int(x['k'])==k
 t=p1[m,ds,'fixed'+str(k)]
 selected.append([m,task(ds),k,c(x['decode_tps']),y['k'],c(y['decode_tps']),pct(100*(float(x['decode_tps'])/float(y['decode_tps'])-1)),'是' if k in [1,15] else '否',c(t['decode_gpu0']),c(t['decode_gpu1'])])
 label=m+' / '+task(ds)
 lines1.append((label,[float(p1[m,ds,'fixed'+str(i)]['decode_tps']) for i in range(1,16)],k))
 lines2.append((label,[r['pct'] for r in distrib if (r['phase'],r['model'],r['dataset'],r['arm'])==('P2',m,ds,TAU)],k))
 e=ef[m,ds,'decode','BestFixed'];ee=ef[m,ds,'e2e','BestFixed']
 primary.append([m,task(ds),k,c(p2[m,ds,'BestFixed']['decode_tps']),c(p2[m,ds,TAU]['decode_tps']),ci(e),ci(ee),'896/896'])
 cuts.append([m,task(ds),ci(e,'lo_fwer','hi_fwer'),verdict(e,'lo_fwer','hi_fwer'),pct(e['gpu0_pct']),pct(e['gpu1_pct']),'/'.join(e[k] for k in ('wins','ties','losses'))])
 for b in ROLES['P2'][1:-1]:
  v=p2[m,ds,TAU];u=p2[m,ds,b]
  prod=float(v['tokens_per_round'])/float(u['tokens_per_round'])
  delay=float(v['round_ms'])/float(u['round_ms'])
  assert abs(prod/delay-float(v['decode_tps'])/float(u['decode_tps']))<1e-9
  dec.append(dict(model=m,dataset=ds,baseline=b,delivered_change_pct=(prod-1)*100,round_time_change_pct=(delay-1)*100,pooled_decode_gain_pct=(prod/delay-1)*100,paired_decode_gain_pct=ef[m,ds,'decode',b]['gain_pct']))
table('decomposition',dec)
svg('P1-depth.svg','P1 development  /  native fixed depth vs decode throughput (tokens/s)',lines1,'line')
svg('P2-tau.svg','P2 evaluation  /  TAU40 emitting rounds by depth (%)',lines2,'bar')
primhead='模型 任务 k 固定tok/s TAU40tok/s 解码收益[95%] 端到端收益[95%] 投机一致'.split()
table('primary',[dict(zip(primhead,row)) for row in primary])
aver=[[m,names(b),ci(avg[m,'decode',b]),ci(avg[m,'e2e',b])] for m in MODELS for b in ROLES['P2'][:-1]]
dyn=[[m,task(ds),names(b),ci(ef[m,ds,'decode',b]),ci(ef[m,ds,'e2e',b])] for m,ds in pairs for b in ROLES['P2'][2:-1]]
def full(m):
 return [[task(ds),names(a),c(v['decode_tps']),c(v['e2e_tps']),c(v['decode_xAR']),c(v['e2e_xAR']),c(v['ttft_ms'])]+[c(v[z]) if v[z]!='' else '—' for z in ('mean_k','mean_accepted','tokens_per_round','round_ms','decisions_per_round')] for ds in TASKS for a in ROLES['P2'] for v in [p2[m,ds,a]]]
starts=(site/'starts').read_text().splitlines()
def bj(t):return dt.datetime.fromtimestamp(t,dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
first=dt.datetime.fromisoformat(starts[0]).timestamp()
times=(root/'events.tsv').read_text().splitlines()
last=max(dt.datetime.fromisoformat(z.split('\t')[0]).timestamp() for z in times if z.endswith('verify\tPASSED'))
result=dict(start_bjt=bj(first),verified_bjt=bj(last),hours=(last-first)/3600,attempts=len(starts),worker_events=anomalies,clock='controller start through latest full verification, before export',events=[x.split('\t') for x in times if '\treport\t' not in x])
(out/'execution.json').write_bytes(dump(result))
sig=sum(verdict(ef[m,ds,'decode','BestFixed'],'lo_fwer','hi_fwer')=='正收益' for m,ds in pairs)
neg=sum(float(ef[m,ds,'decode','BestFixed']['gain_pct'])<0 for m,ds in pairs)
e=ef['4B','HE','e2e','BestFixed']
report=['# TAU40 跨任务固定深度选型与新题复核',caption('P2 主结果'),md(primhead,primary),
'增益和区间均为百分比。每格在 128 个输入上重新计时。投机一致列覆盖七种投机方法对本卡、本阶段普通解码的逐 token 核对。绝对吞吐按总交付量除以总耗时，收益在卡内配对，再取两卡比值的等权几何平均。两列吞吐直接相除与配对收益可能略有不同。',
f'六组主比较有 {sig} 组的 Bonferroni 同时区间下界大于零，{neg} 组的解码点估计低于固定基线。4B 的 HumanEval 端到端收益为 {ci(e)}，按逐项区间判断为{verdict(e)}。区间包含零时，尚未确认方向。',
caption('六项解码同时区间与分卡结果'),md(['模型','任务','收益与同时区间','判断','卡0','卡1','胜/平/负'],cuts),
'每道题按首包后耗时较短的一方获胜。MT-Bench 的两轮耗时合为一场对话。六个主区间使用 0.025/6 和 1−0.025/6 分位点。其余为逐项 95% 区间。',
caption('三个任务等权汇总'),md(['模型','对照','解码收益 [95%]','端到端收益 [95%]'],aver),
caption('P1 开发集选深'),md(['模型','任务','k','最优tok/s','次优k','次优tok/s','领先','边界','卡0','卡1'],selected),
f"9B 在 HumanEval 选到 k={ks['9B']['HE']}，"+('进入了 9～15 档。' if ks['9B']['HE']>=9 else '未进入 9～15 档。')+' P1 每格 32 个输入。按两卡合计的未舍入解码吞吐逐格选深，完全平局取小值。领先幅度相对次优档。P2 保持该深度，不能解释为 P2 上所有深度中的最优值。',
'![P1 固定深度曲线](P1-depth.svg)']
heads=['任务','方法','解码','端到端','解码/AR','端到端/AR','TTFT ms','平均 k','平均 L','交付/轮','ms/轮','判断/轮']
for m in MODELS:report+=[caption(m+' 新题八方法'),md(heads,full(m))]
report += ['吞吐单位为 tok/s。TTFT 为首个非空包的平均等待时间。平均 k、L 和交付量分别使用真实提议数、接受数与首包后实际交付数，分母为有交付的验证轮数。到达输出上限时可能仅交付一部分。轮时以首包后墙钟除以有效轮数，包含真实控制、同步和非交付调度开销。',
caption('TAU40 与动态对照'),md(['模型','任务','对照','解码收益 [95%]','端到端收益 [95%]'],dyn),
caption('收益分解'),md(['模型','任务','每轮交付变化','轮时变化','合并吞吐变化','配对收益'],[[x['model'],task(x['dataset'])]+[pct(x[k]) for k in ('delivered_change_pct','round_time_change_pct','pooled_decode_gain_pct','paired_decode_gain_pct')] for x in dec if x['baseline']=='BestFixed']),
'相对于冻结固定深度，合并吞吐倍数等于每轮交付倍数除以轮时倍数。轮时已经包含读回，等待时长可能覆盖更早发出的计算，不能视为控制器独占成本。逐深度次数和比例见 [深度分布](depth_distribution.csv)，分项见 [机制数据](mechanism.csv)。',
'![P2 动态选深](P2-tau.svg)']
for x in dec:
 if x['baseline']!='BestFixed':continue
 p=x['delivered_change_pct'];t=x['round_time_change_pct']
 a='交付量增加且轮时缩短' if p>=0 and t<=0 else '交付量减少且轮时增加' if p<0 and t>0 else ('交付变化幅度更大' if abs(p)>abs(t) else '轮时变化幅度更大')
 report.append(f"- {x['model']} {task(x['dataset'])} 的每轮交付变化 {pct(p)}，每轮耗时变化 {pct(t)}，{a}。")
report+=[caption('样本、协议和验收'),md(['阶段','请求','AR','投机','第二轮','流式包','投机有效轮'],counts),
'P1 使用先导实验的 16 场双轮 MT-Bench、32 道 GSM8K 和 32 道 HumanEval，所有请求重新计时。P2 在 P1 前封存题单，三项分别为 64 场、128 题、128 题。两批的题号、题面摘要和规范化文本无交集。排除历史 GSM8K 前 272 道及重复题。核对过先导首测、复测、历史 GSM8K 清单和能检索的工程记录，无法排除在其他环境中的历史接触。未使用 SPEED-Bench 封存题。',
'两张普通 RTX 4090 各自 TP1、batch 1。SGLang 0.5.19，非思考、贪心、种子 1，最大生成 1,024 枚，保留自然 EOS。MT 第二轮历史来自同卡 AR 首轮。FP32 GDN、32 槽 ReplaySSM、BF16 完整 KV，原生 NEXTN、目标与草稿延伸 32 路分组 Split-KV，CUDA Graph。固定深度使用原生图，TAU40 使用冻结 F1b、逐枚判断、0.4 定价、提前锁定及一步补齐。加载、编译、预热和资格检查均排除。解码扣除首包的一枚和首包前时间，端到端包含预填充。没有执行生成代码或评估答案质量。',
'P2 使用 10,000 次配对 bootstrap，NumPy PCG64(446)。以题或对话为单位，同卡抽样，MT 再按类别分层。方法和模型共用抽样权重，不重选深度。任务综合采用三项等权几何平均。每题每方法只测一次，区间刻画题目抽样不确定性，无法单独估计同题重复测量波动。',
f"北京时间 {bj(first)} 至 {bj(last)} 完成双阶段验收，共 {(last-first)/3600:.3f} 小时。总控启动 {len(starts)} 次。工作进程异常或续跑事件 {len(anomalies)} 项，见 [执行摘要](execution.json)。另见 [异常与处理](ANOMALIES.md)。",
'[冻结深度](fixed.lock.json) · [P1 排名](P1/stats/depth.csv) · [P2 绝对吞吐](P2/stats/rates.csv) · [P2 配对效应](P2/stats/effects.csv) · [综合](P2/stats/average.csv) · [顺序审计](order.csv) · [复算说明](REPRODUCE.md)']
(out/'REPORT.md').write_text('\n\n'.join(report)+'\n')
(out/'ANOMALIES.md').write_text('# 异常与恢复\n\n'+((site/'notes.md').read_text() if (site/'notes.md').exists() else '未记录额外的现场修复。')+f'\n\n工作进程重试及恢复事件 {len(anomalies)} 项，见 execution.json。原始日志保留于授权机。\n')
(out/'REPRODUCE.md').write_text('''# 离线复核

归档根目录下使用 Python 3.11 或 3.12、NumPy 2.x。执行以下命令，不需要访问模型、题面或 GPU。

    OPENBLAS_NUM_THREADS=1 python3 -B src/recompute.py

按两个阶段分别复算相对计时、轨迹交付、六个 k、逐项及综合区间。原始逐 token 校验和设备身份只在授权机完成，公开记录可复核计数、摘要和统计。私有 protocol.json 的 SHA256 随阶段收据保留。原始输入、输出和部署不随归档分发。

先导代码基于 890393652f7d963938d89ccada4faa2122c38b5c 的 deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145。P1 和 P2 的 deployment.patch 记录相对先导的逐文件适配。src 目录保留队列、统计和现场脚本。相同批次的授权恢复须先检查 tmux、设备和锁，确认没有在跑的进程后在私有批次根目录执行 bash site/launch.sh。制表失败单独执行 source site/env.sh 和 bash site/report.sh "$RUNROOT"，不分派 GPU。

在有 LaTeX 的环境可运行两次 pdflatex tables.tex。P1 和 P2 图分开存为 SVG。
''')
import re
def esc(s):
 return str(s).replace('&',r'\&').replace('%',r'\%').replace('—','--').replace('_',r'\_')
tex=[r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=17mm]{geometry}
\usepackage{booktabs,graphicx,lmodern}
\usepackage[T1]{fontenc}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.18}
\begin{document}
{\LARGE\bfseries Qwen3.5 cross-task evaluation}\par
\medskip
Two RTX 4090 GPUs, TP1, batch 1. Greedy generation, natural EOS or 1,024 tokens.
P1 selects native fixed depth on 80 units. P2 uses 320 disjoint units.
Rates use pooled counts and seconds. Gains use equal log weights per GPU.
No accuracy or program execution is evaluated.
"""]
def tb(title,head,body):
 def row(x):return ' & '.join(map(esc,x))+r' \\'
 tex.extend([r'\subsection*{'+title+'}',r'\begingroup\small\setlength{\tabcolsep}{4pt}\centering',
  r'\begin{tabular}{@{}l'+'r'*(len(head)-1)+r'@{}}\toprule',row(head),r'\midrule'])
 tex.extend(row(x) for x in body)
 tex.extend([r'\bottomrule\end{tabular}\par\endgroup'])
tb('P2. TAU40 versus the frozen fixed depth', ['Model','Task','k','Fixed','TAU40','Decode gain [95\\%]'.replace(chr(92),''),'E2E gain [95%]'],[x[:-1] for x in primary])
tb('P2. Family-wise intervals and card effects',['Model','Task','Adjusted interval','GPU 0','GPU 1','W/T/L'],[x[:3]+x[4:] for x in cuts])
tb('P1. Development selection in tokens/s',['Model','Task','k','Best','Next k','Next','Lead','GPU 0','GPU 1'],[x[:7]+x[8:] for x in selected])
tex.append(r'\medskip Intervals use 10,000 paired draws by prompt or complete dialogue, stratified by GPU and by category for MT. Six primary decode comparisons also have Bonferroni intervals. The selected depth remains fixed in P2.')
for m in MODELS:
 tex.append(r'\clearpage')
 tb(m+' / P2 throughput and emitting rounds',['Task','Method','Decode','E2E','D/AR','E/AR','TTFT','k','L','N','ms','Checks'],full(m))
 tex.append(r'\medskip Rates in tokens/s. TTFT and round time in ms. Mean k, accepted length L, actual delivered tokens N and decisions per emitting round. D/AR and E/AR are card-balanced ratios.')
 tb(m+' / Equal log weights across tasks',['Model','Baseline','Decode [95%]','E2E [95%]'],[x for x in aver if x[0]==m])
tex.append(r'\clearpage')
tb('TAU40 relative to the dynamic baselines',['Model','Task','Baseline','Decode [95%]','E2E [95%]'],dyn)
tex.append(r'\end{document}')
(out/'tables.tex').write_text('\n'.join(tex)+'\n')
for f in out.rglob('*'):
 if not f.is_file():continue
 assert f.suffix not in ('.pt','.jsonl','.safetensors','.bin','.log') and not f.is_symlink()
 if f.suffix!='.gz':
  forbidden=[b'/'+x+b'/' for x in [b'root',b'home',b'Users',b'data01']]+[b'gpu'+b'home',b'GPU-[0-9A-Fa-f]{8}-',b'root'+b'@',b'PRIVATE'+b' KEY']
  assert not re.search(b'|'.join(forbidden),f.read_bytes()),f.name
manifest=out/'CHECKSUMS.sha256'
manifest.write_text(''.join(filehash(f)+'  '+str(f.relative_to(out))+'\n' for f in sorted(out.rglob('*')) if f.is_file() and f!=manifest))
subprocess.run([sys.executable,'-B',str(out/'src/recompute.py')],check=True,cwd=out,env=dict(os.environ,PYTHONPATH=''))
arc=root/'TAU40_P1P2.zip'
with zipfile.ZipFile(arc.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for f in sorted(out.rglob('*')):
  if f.is_file():z.write(f,f.relative_to(root))
arc.with_suffix('.part').replace(arc)
with zipfile.ZipFile(arc) as z:assert z.testzip() is None
(root/'delivery.sha256').write_text(filehash(arc)+'  '+arc.name+'\n')
print('Verified sanitized report and archive',filehash(arc),flush=True)
