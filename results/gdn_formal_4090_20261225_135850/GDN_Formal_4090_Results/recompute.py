"""Rebuild reports using only anonymized ledgers. Python 3.10+, NumPy 1.22+."""
from pathlib import Path
import math,csv,hashlib,gzip,json,io,sys,itertools
from collections import Counter,defaultdict
import numpy as np
MODELS=('9B','4B')
TASKS=('MT','GSM','HE','8K','32K')
WEIGHTS=(.25,.25,.25,.125,.125)
LABEL={'ar':'AR','fixed':'Best Fixed (dev)','dv':'Draft & Verify','specpp':'SpecDec++','svip-tuned':'SVIP','owo':'OWO','ucbspec':'BanditSpec-15','linearTau11':'TAU40 (Ours)','ucb4':'BanditSpec-4'}
NEW=('owo','ucbspec','ucb4')
FIXED={'9B':(3,5,8,5,4),'4B':(3,5,7,5,5)}
NBOOT=50000
OUR='linearTau11'
CLOCKS={'decode':('decode_tokens','decode_seconds'),'e2e':('output_tokens','seconds')}
def need(v,msg):
 if not v:raise ValueError(msg)
def arm(x):return 'fixed' if x.startswith('fixed') else x
def read(p):
 with open(p,newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def encode(rows):
 f=io.StringIO()
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows)
 return f.getvalue().encode()
def validate(data,plan,arms):
 need(tuple(arms)==tuple(LABEL),'arms')
 need(len(plan)==len(data)==896*len(arms)==len(set(x['job_id']for x in data)),'coverage')
 pairs=defaultdict(dict);stat=Counter();cards={}
 for x,j in zip(data,plan,strict=True):
  need(all(x[k]==v for k,v in j.items()),'assignment or order')
  m,d,g,u,t=x['model'],x['dataset'],x['gpu'],x['unit'],x['turn'];a=arm(x['method'])
  need(m in MODELS and d in TASKS and g in ('0','1') and a in arms,'cell')
  need(cards.setdefault(u,(g,d,x['stratum']))==(g,d,x['stratum']),'stratum')
  need(t=='1' or d=='MT' and t=='2','turn')
  block=pairs[m,g,d,u,t]
  need(a not in block,'duplicate');block[a]=x
  n=int(x['output_tokens']);cap=int(x['max_new_tokens'])
  need(cap==(4096 if d in ('8K','32K') else 1024) and x['stop'] in ('length','stop') and 1<=n<=cap and (n==cap or x['stop']=='stop'),'stop')
  need(x['fresh']==x['ids_equal']=='1' and int(x['decode_tokens'])==n-1 and int(x['input_tokens'])>0,'reference')
  s,tt,dec=map(float,(x['seconds'],x['ttft'],x['decode_seconds']))
  need(all(math.isfinite(r) and r>0 for r in (s,tt)) and dec>=0 and (n==1 or dec>0) and abs(s-tt-dec)<1e-7,'time')
  if a!='ar':
   k=list(map(int,x['depth_hist'].split()))
   need(len(k)==15 and min(k)>=0 and int(x['rounds'])==sum(k) and sum(i*n for i,n in enumerate(k,1))==int(x['proposed']),'depths')
   need(int(x['verify_count'])==int(x['non_emitting'])+sum(k) and int(x['non_emitting'])>=0,'counts')
   if a in NEW:need(int(x['decisions'])==sum(k),'decision count')
   need(0<=int(x['accepted'])<=int(x['proposed']),'acceptance count')
   if a=='fixed':need(x['method']=='fixed'+str(FIXED[m][TASKS.index(d)]) and k[int(x['method'][5:])-1]==sum(k) and int(x['decisions'])==0,'native fixed')
   if a=='ucb4':need(not sum(k[4:]),'BanditSpec-4 range')
   if a==OUR:need(k[0]==0 and int(x['proposed'])-int(x['decisions'])==sum(k),'locked terminal')
  need(int(x['position']) in ([0]if a=='ar' else range(1,9)) and x['stage']==('AR' if a=='ar' else 'SD'),'order')
  stat[m,g,d,a]+=1
 need(len(pairs)==896 and len(cards)==384,'subjects')
 for m,g,d,a in itertools.product(MODELS,'01',TASKS,arms):
  need(stat[m,g,d,a]==(16 if d in ('8K','32K') else 64),'stratified count')
 for k,block in pairs.items():
  need(set(block)==set(arms) and set(int(x['position'])for x in block.values())==set(range(9)),'not paired')
  for field in ('input_tokens','output_tokens','decode_tokens','stop'):
   need(len({x[field]for x in block.values()})==1,'AR mismatch')
  if k[2]=='MT':need((*k[:-1],'2' if k[-1]=='1' else '1') in pairs,'missing MT pair')
def verify_feedback(folder,data):
 from tracecheck import Replay
 by={r['job_id']:r for r in data if r['method'] in NEW}
 seen=set();reads=Counter()
 for scope in ('short','speed'):
  with gzip.open(folder/(scope+'_feedback.csv.gz'),'rt',newline='') as f:
   for job,group in itertools.groupby(csv.DictReader(f),key=lambda t:t['job_id']):
    need(job not in seen and job in by,'feedback key')
    x=by[job];seen.add(job);chk=Replay(x['method']);hist=[0]*15;n=0;s=0
    for n,row in enumerate(group,1):
     k=int(row['k']);a=int(row['accepted'])
     need(int(row['round'])==n and 0<=a<=k<=15 and k>=1 and int(row['cpu_pick_ns'])>=0,'trace')
     obs=[int(row[k])for k in ('prev_k','prev_a','dt_ns')] if n>1 else None
     if n==1:need(not any(row[k]for k in ('prev_k','prev_a','dt_ns')),'reset')
     chk.check(k,a,obs)
     hist[k-1]+=1;s+=a;reads[job]+=int(row['feedback_read'])
    need(n==int(x['rounds']) and hist==list(map(int,x['depth_hist'].split())) and s==int(x['accepted']) and reads[job]==int(x['feedback_reads']),'trace totals')
 need(seen=={k for k,v in by.items() if int(v['rounds'])},'trace coverage')
def verify_streams(data,folder,scope):
    data=[x for x in data if x['job_id'].startswith('T' if scope=='short' else 'L')]
    idx={x['job_id']:x for x in data}
    packets={};ledger=defaultdict(Counter)
    with gzip.open(folder/(scope+'_packets.csv.gz'),'rt')as f:
        for x in csv.DictReader(f):
            u=x['job_id'];n=int(x['n']);off=float(x['offset']);old,tt,last,j=packets.get(u,(0,off,0,0))
            need(u in idx and n>old and (old or n==1) and off>=last and int(x['packet'])==j+1,'packet')
            packets[u]=n,tt,off,j+1
    with gzip.open(folder/(scope+'_rounds.csv.gz'),'rt')as f:
        for x in csv.DictReader(f):
            u=x['job_id'];r=idx[u];a=arm(r['method']);c=ledger[u]
            pos,end,k,l=map(int,[x[t]for t in ('before','after','k','accepted')])
            ms=list(map(int,x['decisions'].split()));acts=list(map(int,x['actions'].split()))
            need(a!='ar' and pos==1+c['tokens'] and c['rounds']+1==int(x['round']),'round ordering')
            need(1<=k<=15 and 1<=end-pos<=l+1<=k+1 and (end-pos==l+1 or end==int(r['output_tokens'])),'accepted prefix')
            need(int(x['width'])==k+1 and int(x['draft_steps'])==k-1 and x['graph']=='1','speculation graph')
            if a in NEW:need(ms==[0] and acts==[k],'window picks')
            elif a=='fixed':need(not ms and not acts and k==int(r['method'][5:]),'fixed')
            else:
                need(ms and len(ms)==len(acts) and acts[-1]==k and all(t<0 and ms[j]-t==ms[j+1] for j,t in enumerate(acts[:-1])),'actions')
                need(ms[0]==(2 if a=='specpp' else 1) and ms[-1]<15,'decision start')
                if a in ('specpp','dv','svip-tuned',OUR):
                    need(ms==list(range(ms[0],ms[-1]+1)),'stride')
                    need(k==ms[-1]+1 if a==OUR else k==ms[-1] or (k==15 and ms[-1]==14),'stop')
            c.update(tokens=end-pos,rounds=1,proposed=k,accepted=l,decisions=len(ms),one_more=int(x['one_more']),
                     wall_ns=int(x['wall_ns']),sync_ns=int(x['wait_ns']),switch_ns=int(x['switch_ns']),feedback_reads=int(x['feedback_read']))
            c[k]+=1
    for u,x in idx.items():
        n,t,last,j=packets[u]
        need(n==int(x['output_tokens']) and abs(t-float(x['ttft']))<1e-8 and last<=float(x['seconds'])+1e-8,'packet clock')
        if x['method']!='ar':
            c=ledger[u];need(c['tokens']==n-1 and all(c[k]==int(x[k])for k in ('rounds','proposed','accepted','decisions','one_more','wall_ns','sync_ns','switch_ns','feedback_reads')),'round aggregates')
            need([c[k]for k in range(1,16)]==list(map(int,x['depth_hist'].split())),'histogram')
    return dict(packets=sum(v[-1] for v in packets.values()),rounds=sum(c['rounds']for c in ledger.values()))
def summarize(data,arms,B=NBOOT):
 # Ratio of sums within each GPU. Both turns of a dialogue share one multiplicity.
 rng=np.random.default_rng(446)
 groups=defaultdict(list)
 for x in data:groups[x['model'],x['dataset'],x['gpu']].append(x)
 rates=[];fair=[];fixed=[];contrasts=[];per_gpu=[];depth=[];macro=[];points={}
 def interval(z,alpha=.05):
  return [float(x)for x in np.quantile(z[1:],[alpha/2,1-alpha/2])]
 def summary(m,d,metric,a,z,pooled=None):
  ratio=np.exp(z);lo,hi=interval(ratio)
  r=dict(model=m,dataset=d,metric=metric,arm=a,paired_xAR=ratio[0],xAR_lo95=lo,xAR_hi95=hi)
  if pooled is not None:r.update(tps=pooled[a],pooled_xAR=pooled[a]/pooled['ar'])
  points[m,d,metric,a]=r
  return r
 def relative(m,d,metric,mat):
  gain=100*np.expm1(mat[:,arms.index('ucb4')]-mat[:,arms.index('ucbspec')])
  lo,hi=interval(gain)
  fair.append(dict(model=m,dataset=d,metric=metric,B4_vs_B15_pct=gain[0],lo95=lo,hi95=hi))
  for a in (*NEW,OUR):
   v=100*np.expm1(mat[:,arms.index(a)]-mat[:,arms.index('fixed')])
   lo,hi=interval(v)
   fixed.append(dict(model=m,dataset=d,metric=metric,arm=a,vs_Fixed_pct=v[0],lo95=lo,hi95=hi))
 def compare(m,d,metric,a,z):
  gain=100*np.expm1(z);lo,hi=interval(gain)
  l,h=interval(gain,.005) if metric=='decode' and d!='Mean' and a=='fixed' else ('','')
  contrasts.append(dict(model=m,dataset=d,metric=metric,baseline=a,TAU40_gain_pct=gain[0],lo95=lo,hi95=hi,lo995=l,hi995=h))
 for m in MODELS:
  avg={c:np.zeros((B+1,len(arms))) for c in CLOCKS}
  for d,weight in zip(TASKS,WEIGHTS):
   sums=np.zeros((len(arms),4))
   effects={c:np.zeros_like(avg[c]) for c in CLOCKS}
   for g in '01':
    items=groups[m,d,g]
    units=sorted({(x['stratum'],x['unit'])for x in items})
    idx={u:i for i,(h,u)in enumerate(units)}
    mat=np.zeros((len(units),len(arms),4))
    for x in items:
     mat[idx[x['unit']],arms.index(arm(x['method']))]+=list(map(float,(x['decode_tokens'],x['decode_seconds'],x['output_tokens'],x['seconds'])))
    need(len(units)==(32 if d=='MT' else 16 if d in ('8K','32K') else 64),'unit grouping')
    rng=np.random.default_rng(446+2*TASKS.index(d)+int(g))
    counts=np.ones((B+1,len(units)))
    for h in sorted({h for h,u in units}):
     ids=[j for j,(v,u) in enumerate(units) if h==v]
     counts[1:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=B)
    # All methods emit identical tokens. Use the ratio of elapsed times to
    # cancel the numerator, keeping paired comparisons synchronized.
    sums+=mat.sum(axis=0)
    for ix,c in enumerate(CLOCKS):
     sec=counts@mat[:,:,ix*2+1]
     need(np.all(sec>0),'empty clock')
     effects[c]+=.5*np.log(sec[:,[0]]/sec)
     for a,i in zip(arms,range(len(arms))):
      n=mat[:,i,ix*2].sum()
      per_gpu.append(dict(model=m,dataset=d,gpu=g,metric=c,arm=a,units=len(units),tokens=int(n),seconds=sec[0,i],tps=n/sec[0,i],xAR=sec[0,0]/sec[0,i]))
   for ix,c in enumerate(CLOCKS):
    avg[c]+=weight*effects[c]
    relative(m,d,c,effects[c])
    pool=dict(zip(arms,sums[:,ix*2]/sums[:,ix*2+1]))
    for j,a in enumerate(arms):
     rates.append(summary(m,d,c,a,effects[c][:,j],pool))
     if a!=OUR:compare(m,d,c,a,effects[c][:,arms.index(OUR)]-effects[c][:,j])
   for a in arms[1:]:
    sub=[x for g in '01' for x in groups[m,d,g] if arm(x['method'])==a]
    hist=np.sum([list(map(int,x['depth_hist'].split())) for x in sub],axis=0)
    nr=int(hist.sum());tot=lambda k:sum(int(x[k]) for x in sub)
    need(nr>0,'zero verified rounds')
    cap={'ucbspec':15,'ucb4':4}.get(a)
    init=sum(min(cap,int(x['rounds']))for x in sub) if cap else ''
    never=sum(int(x['rounds'])<=cap for x in sub) if cap else ''
    depth.append(dict(model=m,dataset=d,arm=a,requests=len(sub),rounds=nr,verify=tot('verify_count'),
      proposed=tot('proposed'),accepted=tot('accepted'),avg_k=tot('proposed')/nr,accepted_per_round=tot('accepted')/nr,
      delivery_per_round=tot('decode_tokens')/nr,ms_round=1000*math.fsum(float(x['decode_seconds'])for x in sub)/nr,
      decisions_per_round=tot('decisions')/nr,feedback_reads=tot('feedback_reads'),sync_us_round=tot('sync_ns')/1000/nr,
      switch_us_round=tot('switch_ns')/1000/nr,init_rounds=init,init_pct=100*init/nr if cap else '',requests_no_ucb=never,
      **{'k'+str(k+1):int(v)for k,v in enumerate(hist)}))
  for c in CLOCKS:
   relative(m,'Mean',c,avg[c])
   for j,a in enumerate(arms):
    macro.append(summary(m,'Mean',c,a,avg[c][:,j]))
    if a!=OUR:compare(m,'Mean',c,a,avg[c][:,arms.index(OUR)]-avg[c][:,j])
 results={k+'.csv':encode(v)for k,v in dict(rates=rates,macro=macro,comparisons=contrasts,bandit=fair,vs_fixed=fixed,per_gpu=per_gpu,depth=depth).items()}
 main=arms[:-1];sup=('fixed','ucbspec','ucb4',OUR)
 md=['# Qwen3.5 GDN · 正式主实验与动作范围对照','',
     '双 RTX 4090 独立 TP1，batch 1。每模型每方法 448 次，同题同卡。主实验 7,168 次，BanditSpec-4 另测 896 次。下表按实测值排名。倍率以同批 AR 为分母。','']
 tex=[r'\documentclass[10pt,a4paper]{article}',r'\usepackage[margin=16mm]{geometry}',r'\usepackage{booktabs,graphicx}',r'\setlength{\parindent}{0pt}',r'\begin{document}',r'\pagestyle{empty}']
 for metric in CLOCKS:
  title='Decode' if metric=='decode' else 'End-to-end'
  for supplement,subset in ((False,main),(True,sup)):
   if len(tex)>6:tex.append(r'\clearpage')
   tex.append(r'{\Large\bfseries Qwen3.5 GDN \quad '+title+(' -- BanditSpec range sensitivity' if supplement else ' -- Main results')+r'}\par\medskip')
   for m in MODELS:
    key='supp' if supplement else 'main'
    line=m+' · '+('解码' if metric=='decode' else '端到端')+(' · BanditSpec 公平性补充' if supplement else ' · 八方法主表')
    md+=['## '+line,'','| 方法 | MT-Bench | GSM8K | HumanEval | SPEED 8K | SPEED 32K | Mean |','|---|---:|---:|---:|---:|---:|---:|']
    body=[r'\begin{table*}[!htbp]',r'\centering',r'\caption{Qwen3.5-'+m+'. '+title+' throughput (tokens/s) and paired speedup over AR.'+(' Action range comparison.' if supplement else '')+'}',r'\label{tab:gdn-'+metric+'-'+key+'-'+m+'}',r'\smallskip',r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.32}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',r'Method & MT-Bench & GSM8K & HumanEval & SPEED 8K & SPEED 32K & Mean \\',r'\midrule']
    for a in subset:
     cells=[];tcells=[]
     for d in (*TASKS,'Mean'):
      r=points[m,d,metric,a];v='paired_xAR' if d=='Mean' else 'tps'
      txt=('' if d=='Mean' else f"{r['tps']:.3f} (")+f"{r['paired_xAR']:.3f}×"+('' if d=='Mean' else ')')
      high=r[v]==max(points[m,d,metric,b][v] for b in subset)
      cells.append('**'+txt+'**' if high else txt)
      txt=txt.replace('×',r'$\times$')
      tcells.append(r'\textbf{'+txt+'}' if high else txt)
     md.append('| '+' | '.join([LABEL[a],*cells])+' |')
     body.append(' & '.join([LABEL[a].replace('&',r'\&'),*tcells])+r' \\')
    body.append(r'\midrule')
    for base in (('ucbspec','ucb4') if supplement else ('fixed',)):
     vs=[x for x in contrasts if x['model']==m and x['metric']==metric and x['baseline']==base]
     change=[f"{x['TAU40_gain_pct']:+.3f}%" for x in vs]
     label='TAU40 vs. '+LABEL[base]
     body.append(' & '.join([label]+[v.replace('%',r'\%')for v in change])+r' \\')
     md.append('| '+' | '.join([label]+change)+' |')
    if supplement:
     change=[f"{x['B4_vs_B15_pct']:+.3f}%" for x in fair if x['model']==m and x['metric']==metric]
     need(len(change)==6,'BanditSpec comparison')
     body.append(' & '.join(['B4 vs. B15']+[v.replace('%',r'\%')for v in change])+r' \\')
     md.append('| '+' | '.join(['B4 vs. B15']+change)+' |')
    body.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table*}'])
    results[key+'_'+metric+'_'+m+'.tex']=('\n'.join(body)+'\n').encode()
    tex+=body
    md.append('')
   tex+=[r'\small Each GPU processes half of each task. Rates pool tokens and time. Speedups are geometric means of per-GPU ratios. The four benchmarks have equal weight. SPEED 8K and 32K each receive one eighth. Short outputs are capped at 1,024 tokens and long outputs at 4,096. Greedy decoding, batch size 1, two independent RTX 4090 GPUs.\par',r'\medskip OWO and BanditSpec are window-selection adaptations. Both BanditSpec variants start fresh on every request and share the same UCB reward and bonus. Only the eligible depths and the resulting initial sweep differ.\par']
 tex.append(r'\end{document}')
 results['paper.tex']=('\n'.join(tex)+'\n').encode()
 for key,fn in (('main','TAU40_Main_Eight.tex'),('supp','TAU40_Bandit_Fairness.tex')):
  both=[r'% Use booktabs and graphicx. For embedding: \def\TAUinline{}\input{'+fn+'}',
        r'\ifdefined\TAUinline',r'  \let\TAUmainend\relax',r'\else',
        r'  \documentclass[10pt,a4paper]{article}',r'  \usepackage[margin=16mm]{geometry}',
        r'  \usepackage{booktabs,graphicx}',r'  \def\TAUmainend{\end{document}}',r'  \begin{document}',r'  \pagestyle{empty}',r'\fi']
  for m in MODELS:
   fragment=results[f'{key}_decode_{m}.tex'].decode()
   note=(r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '
         r'Rates use total decode tokens divided by total decode time. Speedups use the geometric mean of within-GPU ratios. '
         r'The mean weights the four benchmarks equally and splits the SPEED weight between 8K and 32K. '
         + (r'B4 and B15 use the same UCB rule with depths 1--4 and 1--15 respectively. Exploration is timed.' if key=='supp' else
            r'Best Fixed uses development-set depths. Stopping and window policies use native single-chain MTP. Bold marks the highest point estimate.')
         + r'\end{minipage}')
   both.append(fragment.replace(r'\end{table*}',note+'\n'+r'\end{table*}'))
  results[fn]=('\n'.join(both+[r'\TAUmainend'])+'\n').encode()
 md+=['## 配对收益与范围敏感性','','解码增益与逐项 95% 区间，单位为 %。最后一列比较两种候选范围。','',
      '| 模型 | 任务 | TAU40 / OWO | TAU40 / B15 | TAU40 / B4 | B4 / B15 |','|---|---|---:|---:|---:|---:|']
 def fmt(x,k):return f"{x[k]:+.3f} [{x['lo95']:+.3f}, {x['hi95']:+.3f}]"
 for v in fair:
  if v['metric']!='decode':continue
  sub=[x for x in contrasts if (x['model'],x['dataset'],x['metric'])==(v['model'],v['dataset'],'decode')]
  md.append('| '+' | '.join([v['model'],v['dataset']]+[fmt(next(x for x in sub if x['baseline']==b),'TAU40_gain_pct') for b in ('owo','ucbspec','ucb4')]+[fmt(v,'B4_vs_B15_pct')])+' |')
 md+=['','## 探索与接受长度','','| 模型 | 任务 | 方法 | 平均 k | 接受/轮 | 初始探索轮占比 | 未进入后续 UCB 的请求 |','|---|---|---|---:|---:|---:|---:|']
 for r in depth:
  if r['arm'] in ('ucbspec','ucb4'):
   md.append(f"| {r['model']} | {r['dataset']} | {LABEL[r['arm']]} | {r['avg_k']:.3f} | {r['accepted_per_round']:.3f} | {r['init_pct']:.3f}% | {r['requests_no_ucb']}/{r['requests']} |")
 md+=['','## 统计口径','',
      '短任务复用 P2 题单，MT 64 场双轮，GSM8K 与 HumanEval 各 128 题，上限 1,024。SPEED 复用原高熵 open_books 留出题，8K、32K 各 32 题，上限 4,096。本批为冻结题单复测。原生单链 MTP、FP32 GDN、完整 BF16 KV、ReplaySSM 32 槽，贪心、自然 EOS。每次投机均核对本轮对齐 AR 的逐 token 输出。',
      '解码剔除首包，端到端含预填充。绝对值为合计交付量除以合计耗时。倍率先同卡汇总再两卡等权取几何平均。四基准几何等权，SPEED 两档各 1/8。短任务和长任务分别执行。每题每法仅计时一次，区间仅反映题间抽样。',
      f'配对 Bootstrap {B:,} 次，按任务和卡分层，MT 再分类型并绑定两轮，SPEED 再分档内长度四分位。comparisons.csv 的 lo995、hi995 是 10 个相对 Fixed 的解码主比较的 Bonferroni 校正区间，其余 95% 区间作描述。单次测量不能分离全部计时漂移。',
      '各论文方法采用原生 MTP 单链控制规则移植。OWO 以 8 轮历史估算预算。两种 BanditSpec 每请求重置，以相同吞吐奖励、时间边界和探索项，分别按 1 至 15 或 1 至 4 各访问一次，再自适应选择。探索、读回、切图时间全部保留。补充组单独报告。']
 results['REPORT.md']=('\n'.join(md)+'\n').encode()
 return results

def verify(folder):
 p=Path(folder)
 for line in (p/'CHECKSUMS.sha256').read_text().splitlines():
  h,f=line.split('  ',1);need(Path(f).name==f and sha(p/f)==h,'digest '+f)
 d=json.loads((p/'design.json').read_bytes())
 data=read(p/'requests.csv');plan=read(p/'jobs.csv')
 need(d['stats']['bootstrap']==NBOOT and d['jobs_sha256']==sha(p/'jobs.csv'),'frozen design')
 validate(data,plan,d['arms'])
 verify_feedback(p,data)
 for scope in ('short','speed'):
  counts=verify_streams(data,p,scope)
  need(all(d['counts'][scope][k]==v for k,v in counts.items()),'trace coverage')
 computed=summarize(data,d['arms'],NBOOT)
 for f,b in computed.items():
  if f.endswith('.csv'):
   rows=read(p/f);again=list(csv.DictReader(io.StringIO(b.decode())))
   need(len(rows)==len(again),'size')
   for a,z in zip(rows,again,strict=True):
    need(a.keys()==z.keys(),'columns')
    for k,v in a.items():
     if v==z[k]:continue
     need(math.isclose(float(v),float(z[k]),rel_tol=1e-8,abs_tol=1e-8),f+' '+k)
  else:need((p/f).read_bytes()==b,'changed '+f)
 print('Verified',len(data),'requests, paired tables, packets, graph rounds and policy traces')
if __name__=='__main__':
 need(__debug__,'assertions required')
 verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
