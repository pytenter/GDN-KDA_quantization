"""Rebuild reports using only anonymized ledgers. Python 3.10+, NumPy 1.22+."""
from pathlib import Path
import math,csv,hashlib,gzip,json,io,sys,itertools
from collections import Counter,defaultdict
import numpy as np
MODELS=('9B','4B')
TASKS=('MT','GSM','HE','8K','32K')
WEIGHTS=(.25,.25,.25,.125,.125)
LABEL={'ar':'AR','fixed':'Best Fixed (dev)','owo':'Online Window Optimization · ACL 2025','ucbspec':'BanditSpec (UCBSpec) · ICML 2025','linearTau11':'TAU40'}
NEW=('owo','ucbspec')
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
 need(len(plan)==len(data)==96*len(arms)==len(set(x['job_id']for x in data)),'coverage')
 pairs=defaultdict(dict);stat=Counter();cards={}
 for x,j in zip(data,plan,strict=True):
  need(all(x[k]==v for k,v in j.items()),'assignment or order')
  m,d,g,u,t=x['model'],x['dataset'],x['gpu'],x['unit'],x['turn'];a=arm(x['method'])
  need(m in MODELS and d in TASKS and g=='0' and x['block'] in ('0','1') and a in arms,'cell')
  need(cards.setdefault(u,(g,d,x['stratum']))==(g,d,x['stratum']),'stratum')
  need(t=='1' or d=='MT' and t=='2','turn')
  block=pairs[m,g,d,u,t]
  need(a not in block,'duplicate');block[a]=x
  n=int(x['output_tokens']);cap=int(x['max_new_tokens'])
  need(cap==1024 and x['stop'] in ('length','stop') and 1<=n<=cap and (n==cap or x['stop']=='stop'),'stop')
  need(x['fresh']==x['ids_equal']=='1' and int(x['decode_tokens'])==n-1 and int(x['input_tokens'])>0,'reference')
  s,tt,dec=map(float,(x['seconds'],x['ttft'],x['decode_seconds']))
  need(all(math.isfinite(r) and r>0 for r in (s,tt)) and dec>=0 and (n==1 or dec>0) and abs(s-tt-dec)<1e-7,'time')
  if a!='ar':
   k=list(map(int,x['depth_hist'].split()))
   need(len(k)==15 and min(k)>=0 and int(x['rounds'])==sum(k) and sum(i*n for i,n in enumerate(k,1))==int(x['proposed']),'depths')
   need(int(x['verify_count'])==int(x['non_emitting'])+sum(k) and int(x['non_emitting'])>=0,'counts')
   if a in NEW:need(int(x['decisions'])==sum(k),'decision count')
  stat[m,g,d,a]+=1
 need(len(pairs)==96 and len(cards)==40,'subjects')
 for m,g,d,a in itertools.product(MODELS,'0',TASKS,arms):
  need(stat[m,g,d,a]==(16 if d=='MT' else 8),'stratified count')
 for k,block in pairs.items():
  need(set(block)==set(arms),'not paired')
  for field in ('input_tokens','output_tokens','decode_tokens','stop'):
   need(len({x[field]for x in block.values()})==1,'AR mismatch')
  if k[2]=='MT':need((*k[:-1],'2' if k[-1]=='1' else '1') in pairs,'missing MT pair')
def verify_feedback(folder,data):
 from tracecheck import Replay
 by={r['job_id']:r for r in data if r['method'] in NEW}
 seen=set();reads=Counter()
 for scope in ('pilot',):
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
def summarize(data,arms,B=10000):
 # Ratio of sums within each GPU. Both turns of a dialogue share one multiplicity.
 rng=np.random.default_rng(446)
 groups=defaultdict(list)
 for x in data:groups[x['model'],x['dataset'],x['gpu']].append(x)
 rates=[];fixed=[];contrasts=[];per_gpu=[];depth=[];macro=[];points={}
 def interval(z,alpha=.05):
  return [float(x)for x in np.quantile(z[1:],[alpha/2,1-alpha/2])]
 def summary(m,d,metric,a,z,pooled=None):
  ratio=np.exp(z);lo,hi=interval(ratio)
  r=dict(model=m,dataset=d,metric=metric,arm=a,paired_xAR=ratio[0],xAR_lo95=lo,xAR_hi95=hi)
  if pooled is not None:r.update(tps=pooled[a],pooled_xAR=pooled[a]/pooled['ar'])
  points[m,d,metric,a]=r
  return r
 def relative(m,d,metric,mat):
  for a in (*NEW,OUR):
   v=100*np.expm1(mat[:,arms.index(a)]-mat[:,arms.index('fixed')])
   lo,hi=interval(v)
   fixed.append(dict(model=m,dataset=d,metric=metric,arm=a,vs_Fixed_pct=v[0],lo95=lo,hi95=hi))
 def compare(m,d,metric,a,z):
  gain=100*np.expm1(z);lo,hi=interval(gain)
  contrasts.append(dict(model=m,dataset=d,metric=metric,baseline=a,TAU40_gain_pct=gain[0],lo95=lo,hi95=hi))
 for m in MODELS:
  avg={c:np.zeros((B+1,len(arms))) for c in CLOCKS}
  for d,weight in zip(TASKS,WEIGHTS):
   sums=np.zeros((len(arms),4))
   effects={c:np.zeros_like(avg[c]) for c in CLOCKS}
   for g in '0':
    items=groups[m,d,g]
    units=sorted({(x['block'],x['unit'])for x in items})
    idx={u:i for i,(h,u)in enumerate(units)}
    mat=np.zeros((len(units),len(arms),4))
    for x in items:
     mat[idx[x['unit']],arms.index(arm(x['method']))]+=list(map(float,(x['decode_tokens'],x['decode_seconds'],x['output_tokens'],x['seconds'])))
    need(len(units)==8 and Counter(a for a,_ in units)=={'0':4,'1':4},'unit grouping')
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
     effects[c]+=np.log(sec[:,[0]]/sec)
     for a,i in zip(arms,range(len(arms))):
      n=mat[:,i,ix*2].sum()
      per_gpu.append(dict(model=m,dataset=d,gpu=g,metric=c,arm=a,units=len(units),tokens=int(n),seconds=sec[0,i],tps=n/sec[0,i],xAR=sec[0,0]/sec[0,i]))
   for ix,c in enumerate(CLOCKS):
    avg[c]+=weight*effects[c]
    relative(m,d,c,effects[c])
    pool=dict(zip(arms,sums[:,ix*2]/sums[:,ix*2+1]))
    for j,a in enumerate(arms):
     rates.append(summary(m,d,c,a,effects[c][:,j],pool))
     if a!='ar':compare(m,d,c,a,effects[c][:,arms.index(OUR)]-effects[c][:,j])
   for a in arms[1:]:
    sub=[x for g in '0' for x in groups[m,d,g] if arm(x['method'])==a]
    hist=np.sum([list(map(int,x['depth_hist'].split())) for x in sub],axis=0)
    nr=int(hist.sum());tot=lambda k:sum(int(x[k]) for x in sub)
    need(nr>0,'zero verified rounds')
    depth.append(dict(model=m,dataset=d,arm=a,rounds=nr,avg_k=tot('proposed')/nr,accepted_per_round=tot('accepted')/nr,
       pct_ge4=100*sum(hist[3:])/nr,decisions_per_round=tot('decisions')/nr,readbacks=tot('feedback_reads'),
       init_rounds=sum(min(15,int(x['rounds']))for x in sub) if a=='ucbspec' else '',
       pct_in_initialization=100*sum(min(15,int(x['rounds']))for x in sub)/nr if a=='ucbspec' else '',
       requests_never_exploiting=sum(int(x['rounds'])<=15 for x in sub) if a=='ucbspec' else '',
       sync_us_per_round=tot('sync_ns')/nr/1000,**{'k'+str(i+1):v for i,v in enumerate(hist)}))
  for c in CLOCKS:
   relative(m,'Mean',c,avg[c])
   for j,a in enumerate(arms):
    macro.append(summary(m,'Mean',c,a,avg[c][:,j]))
    if a!='ar':compare(m,'Mean',c,a,avg[c][:,arms.index(OUR)]-avg[c][:,j])
 results={k+'.csv':encode(v)for k,v in dict(rates=rates,vs_fixed=fixed,comparisons=contrasts,per_gpu=per_gpu,depth=depth,macro=macro).items()}
 md=['# 开发集试跑 · Qwen3.5 + ReplaySSM','',
     '试跑共 {:,} 次，每种方法每个模型 48 次。每格为解码 tok/s 和相对同卡普通解码的倍率，均保留三位小数。'.format(len(data)),
     'MT-Bench 8 段双轮对话，GSM8K 与 HumanEval 各 8 题，SPEED-Bench 高熵开发题 8K、32K 各 8 题。所有输出上限均为 1,024。开发题已用于方法开发或选深，结果仅作初筛，不与正式留出表合并。','']
 for m in MODELS:
  md+=['## Qwen3.5-'+m,'','| 方法 | MT-Bench | GSM8K | HumanEval | SPEED 8K | SPEED 32K | Mean |','|---|---:|---:|---:|---:|---:|---:|']
  tex=['% Development pilot only, '+m+', max output 1024',r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Method & MT-Bench & GSM8K & HumanEval & SPEED 8K & SPEED 32K & Mean \\',r'\midrule']
  for a in arms:
   cells=[]
   for d in (*TASKS,'Mean'):
    r=points[m,d,'decode',a]
    cells.append(f"{r['tps']:.3f} ({r['paired_xAR']:.3f}×)" if d!='Mean' else f"{r['paired_xAR']:.3f}×")
   md.append('| '+' | '.join([LABEL[a],*cells])+' |')
   tex.append(' & '.join([LABEL[a].replace('&',r'\&').replace(' · ', ', ')]+[v.replace('×',r'$\times$')for v in cells])+r' \\')
  tex+=[r'\bottomrule',r'\end{tabular}']
  results[m+'.tex']=('\n'.join(tex)+'\n').encode()
  md+=['']
  md+=['| 相对 Best Fixed 的解码增益 | MT-Bench | GSM8K | HumanEval | SPEED 8K | SPEED 32K | Mean |','|---|---:|---:|---:|---:|---:|---:|']
  for a in (*NEW,OUR):
   row=[v for v in fixed if (v['model'],v['metric'],v['arm'])==(m,'decode',a)]
   md.append('| '+' | '.join([LABEL[a]]+[f"{v['vs_Fixed_pct']:+.3f}%" for v in row])+' |')
  md+=['']
  for a in ('fixed',*NEW):
   r=next(x for x in contrasts if x['baseline']==a and x['model']==m and x['metric']=='decode' and x['dataset']=='Mean')
   md+=[f"TAU40 相对 {LABEL[a]} 的四任务综合增益为 {r['TAU40_gain_pct']:+.3f}%，描述性 95% 区间 [{r['lo95']:+.3f}%, {r['hi95']:+.3f}%]。",'']
  md+=['| 选深诊断 | 平均草稿枚数 | ≥4 枚占比 | 平均接受枚数 | 读回同步 μs/轮 |','|---|---:|---:|---:|---:|']
  for a in arms[1:]:
   sub=[r for r in depth if r['model']==m and r['arm']==a]
   def avgcol(key):return sum(r[key]*r['rounds'] for r in sub)/sum(r['rounds'] for r in sub)
   md+=[f"| {LABEL[a]} | {avgcol('avg_k'):.3f} | {avgcol('pct_ge4'):.3f}% | {avgcol('accepted_per_round'):.3f} | {avgcol('sync_us_per_round'):.3f} |"]
  bs=[r for r in depth if r['model']==m and r['arm']=='ucbspec']
  na=sum(x['requests_never_exploiting'] for x in bs)
  p=100*sum(x['init_rounds'] for x in bs)/sum(x['rounds'] for x in bs)
  md+=['',f'BanditSpec 的 {p:.3f}% 验证轮用于初始探索，48 次请求中有 {na} 次在进入 UCB 选深前已经结束。诊断按轮汇总，读回同步仅含显式 CPU 标量等待。','']
 md+=['## 统计与复现说明','',
      '根据用户更新指令，全部请求在同一张普通 RTX 4090 的 GPU 0 串行测量。解码吞吐为首包后交付总量除以对应总秒数，倍率按相同任务的本轮 AR 计算。原分卡仅作抽样分层，不存在第二张卡的方向检验。',
      'Mean 按四个 benchmark 等权取几何均值，SPEED 两档各占 1/8。分层配对 Bootstrap 以题为单位，MT 两轮绑定，按任务与原题组分层抽样 10,000 次。每档仅 8 题，每个原题组 4 题，区间只描述这次试跑，不做显著性判断。',
      '四个投机组共用原生 MTP 单链和验证引擎，AR 为无投机参考。各论文名称表示相应控制规则的移植。Online Window Optimization 使用近期接受率和本机轮耗时估计。BanditSpec 使用 1 至 15 枚的 UCBSpec 选长适配，探索尺度见 design.json。资格检查另测的 1 至 4 枚实现不参与排名。',
      'Best Fixed 深度按表中列顺序，9B 为 3 / 5 / 8 / 5 / 4，4B 为 3 / 5 / 7 / 5 / 5。详细端到端数据见 rates.csv，逐项比较见 comparisons.csv。']
 md+=['## 端到端与控制器对照','',
      '每格为相对收益（%），依次给出解码和含预填充的端到端结果。原组别 block 仅标记题目来源。','',
      '| 模型 | 任务 | OWO / Fixed | UCBSpec / Fixed | TAU40 / Fixed | TAU40 / OWO | TAU40 / UCBSpec |',
      '|---|---|---:|---:|---:|---:|---:|']
 for m in MODELS:
  for d in (*TASKS,'Mean'):
   def ratio(x,y,c):return 100*(points[m,d,c,x]['paired_xAR']/points[m,d,c,y]['paired_xAR']-1)
   row=[' / '.join(f'{ratio(x,y,c):+.3f}'for c in CLOCKS) for x,y in [('owo','fixed'),('ucbspec','fixed'),(OUR,'fixed'),(OUR,'owo'),(OUR,'ucbspec')]]
   md.append('| '+' | '.join([m,d,*row])+' |')
 md+=['','每个请求都从零开始积累反馈。较短的输出让 UCBSpec 在探索阶段花费的轮次占比更高。1,024 枚上限也限制了探索后可用于利用历史经验的轮数。开发题与单次计时不足以作正式泛化结论。']
 results['REPORT.md']=('\n'.join(md)+'\n').encode()
 return results
def verify(folder):
 p=Path(folder)
 for line in (p/'CHECKSUMS.sha256').read_text().splitlines():
  h,f=line.split('  ',1);need(Path(f).name==f and sha(p/f)==h,'digest '+f)
 d=json.loads((p/'design.json').read_bytes())
 data=read(p/'requests.csv');plan=read(p/'jobs.csv')
 validate(data,plan,d['arms']);verify_feedback(p,data)
 computed=summarize(data,d['arms'],d['stats']['bootstrap'])
 for f,b in computed.items():
  if f.endswith('.csv'):
   rows=read(p/f);again=list(csv.DictReader(io.StringIO(b.decode())))
   need(len(rows)==len(again),'size')
   for a,z in zip(rows,again):
    for k,v in a.items():
     if v==z[k]:continue
     need(math.isclose(float(v),float(z[k]),rel_tol=1e-8,abs_tol=1e-8),f+' '+k)
  else:need((p/f).read_bytes()==b,'changed '+f)
 print('Verified',len(data),'natural requests, paired tables and new policy traces')
if __name__=='__main__':
 need(__debug__,'assertions required')
 verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
