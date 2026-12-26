"""Independent streaming re-analysis of anonymized P0-1 ledgers. Python 3.10+, NumPy >=1.22."""
from pathlib import Path
from collections import Counter,defaultdict
import math,csv,gzip,hashlib,json,io,sys,itertools
import numpy as np
D=Path(__file__).resolve().parent
BANDS=['8K','32K'];MODELS=['9B','4B']
AR,FX,ST,FT,SH,FC,CA=['A1','Fixed','STATIC40','FULL40','SHUFFLED','FORCE15','CAL']
ARMS=[AR,FX,ST,FT,SH];DIAG=[FC,CA]
def read(n):
 p=D/n
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:yield from csv.DictReader(f)
def csvb(rows):
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
 w.writeheader();w.writerows(rows);return f.getvalue().encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def checkplan(pool,row,key):
 a=[]
 for i in itertools.count():
  b=f"{row['seed']}|{row['model']}|{row['dataset']}|{key}|{i}".encode()
  g=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(b).digest(),'big')))
  a.extend(g.permutation(pool))
  if len(a)>=4096:break
 assert row['pool_sha']==sha(bytes(pool)) and int(row['pool'])==len(pool) and row['plan_sha']==sha(bytes(a[:4096]))
 return a[:4096]
def fnum(x):return f'{x:.3f}'
def fp(x):return f'{x:+.3f}'
def reduce():
 data=list(read('measurements.csv'));panel=list(read('units.csv'))
 assert len(data)==704==len({r['request'] for r in data})
 assert Counter(x['method']for x in data)=={a:64*(3 if a in [FT,SH] else 1) for a in ARMS+DIAG}
 units={x['unit']:x for x in panel};assert len(units)==32
 assert Counter((x['dataset'],x['stratum'],x['fold']) for x in panel)=={k:2 for k in itertools.product(BANDS,['high','low'],'0123')}
 grouped=defaultdict(list);idx={};ref={}
 for x in data:
  m,u,a=x['model'],x['unit'],x['method'];p=units[u];r=int(x['rep'])
  assert p['dataset']==x['dataset'] and p['stratum']==x['stratum'] and p['fold']==x['fold']
  assert x['gpu']=='0' and int(x['cap'])==4096 and x['matches_A1']=='1'
  assert x['stop'] in ('stop','length') and 0<int(x['output'])<=4096 and int(x['first'])==1
  v=(x['output'],x['input'],x['stop']);assert ref.setdefault((m,u),v)==v
  assert (m,u,a,r) not in idx and r in (range(3) if a in [FT,SH] else [0])
  assert int(x['input'])==int(p['length'])
  idx[m,u,a,r]=x;grouped[m,u,a].append(x)
  if a in ARMS:
   assert abs(float(x['seconds'])-float(x['ttft'])-float(x['decode_s']))<1e-7
  else:assert not x['seconds'] and not x['decode_s']
 assert len(idx)==704
 for m,u in itertools.product(MODELS,units):
  for a in ARMS+DIAG:assert len(grouped[m,u,a])==(3 if a in [FT,SH]else 1)
  for r in range(3):
   x,y=idx[m,u,FT,r],idx[m,u,SH,r]
   assert x['first_arm']==y['first_arm'] and (x['first_arm']==FT)==(int(x['request'])<int(y['request']))
   assert abs(int(x['request'])-int(y['request']))==1 and int(x['seed'])==int(y['seed'])==446+r
 for m,d,s,r in itertools.product(MODELS,BANDS,['low','high'],range(3)):
  assert sum(idx[m,u,FT,r]['first_arm']==FT for u,p in units.items()if (p['dataset'],p['stratum'])==(d,s))==4
 schedules={};cal=defaultdict(list);anchor=defaultdict(list)
 byid={x['request']:x for x in data};track=defaultdict(Counter);depth=defaultdict(Counter)
 for v in read('rounds.csv.gz'):
  i=v['request'];x=byid[i];m,u,a=x['model'],x['unit'],x['method'];key=(m,u);c=track[i]
  k,l,n,j,b=map(int,(v['k'],v['L'],v['delivered'],v['index'],v['before']))
  assert a!=AR and j==c['r'] and b==1+c['out'] and 2<=k<=15 and 0<=l<=k and 1<=n<=l+1 and (n==l+1 or b+n==int(x['output']))
  assert int(v['width'])==k+1 and int(v['graph'])==1 and int(v['steps'])==k-1
  if a==FX:assert not v['raw'] and not v['applied'] and k==(4 if m=='9B' and x['dataset']=='32K' else 5)
  else:
   raw=list(map(int,v['raw'].split()));act=list(map(int,v['applied'].split()));side=int(v['side_k'])
   assert len(raw)==len(act)==side-1 and act==[-1]*(side-2)+[side] and 2<=side<=15
   for h,(z,e) in enumerate(zip(raw,act),1):
    assert z in (-1,h+1,h+16) and (z>0 or h<14)
    orig=z if z<=15 else z-15
    if a!=SH:assert orig==e
    c['changed']+=orig!=e
   c['decisions']+=len(raw)
   if a!=FC:assert side==k
   else:
    assert k==15
    anchor[key].append((b,side,l,int(x['output'])-b>16))
   if a==ST:assert k==5
   if a==CA:cal[key].append(k)
   if a==SH:
    assert int(v['plan_index'])==j
    schedules.setdefault((m,u,x['seed']),[]).append(k)
  c['r']+=1;c['out']+=n;c['draft']+=k;c['accepted']+=l;c['sync']+=int(v['sync_ns']);c['switch']+=int(v['switch_ns'])
  depth[i][k]+=1
 for i,x in byid.items():
  if x['method']==AR:continue
  c=track[i]
  for field,n in [('rounds','r'),('proposed','draft'),('accepted','accepted'),('decisions','decisions'),('sync_ns','sync'),('switch_ns','switch'),('changed','changed')]:assert int(x[field])==c[n],(i,n)
  assert c['out']==int(x['output'])-1 and int(x['verifies'])>=c['r']
  assert [depth[i][j]for j in range(1,16)]==list(map(int,x['hist'].split()))
 donors=list(read('sources.csv'));assert len(donors)==192
 used=set()
 for x in donors:
  m,u,seed=x['model'],x['unit'],x['seed'];q=units[u];used.add((m,u,seed))
  ids=sorted(v for v,y in units.items()if y['dataset']==q['dataset'] and y['stratum']==q['stratum'] and y['fold']!=q['fold'])
  assert sorted(x['donors'].split())==ids and len(ids)==6 and u not in ids
  pool=sum([cal[m,v] for v in sorted(ids,key=lambda z:units[z]['key'])],[])
  plan=checkplan(pool,x,q['key']);got=schedules.get((m,u,seed),[])
  assert got==plan[:len(got)] and len(got)==int(idx[m,u,SH,int(seed)-446]['rounds'])
 assert len(used)==192
 anchors=list(read('anchors.csv.gz'));A={}
 for row in anchors:
  k=(row['model'],row['unit']);v=anchor[k][int(row['index'])]
  assert tuple(map(int,[row[x] for x in ('before','k','L15','valid')]))==v
  assert (k,row['index'])not in A;A[k,row['index']]=v
 assert len(A)==sum(map(len,anchor.values()))
 def ci(arr):
  a,b,c,d=np.quantile(arr,[.025,.975,.003125,.996875]);return dict(lo=a,hi=b,lo_sim=c,hi_sim=d)
 def comp(u,m):
  vals=anchor[m,u];good=[(k,l)for b,k,l,v in vals if v];N=len(good)
  p=dict(model=m,unit=u,dataset=units[u]['dataset'],stratum=units[u]['stratum'],starts=N,tail=len(vals)-N)
  if not N:return dict(p,k='',orig='',perm='',delta='',mc='',mc_se='',budget='',reason='no start with >16 remaining')
  ks,ls=np.array(good,dtype=np.int32).T
  # Independent survival-sum identity for exact shuffled expectation.
  e=1+sum(np.sum(ks>=z)*np.sum(ls>=z) for z in range(1,16))/(N*N)
  o=1+np.minimum(ks,ls).mean()
  rng=np.random.Generator(np.random.PCG64(446))
  sh=rng.permuted(np.broadcast_to(ks,(1000,N)),axis=1)
  assert np.all(np.sort(sh,axis=-1)==np.sort(ks)) and np.all(sh.sum(1)==sum(ks))
  sample=1+np.minimum(sh,ls).mean(1)
  return dict(p,k=ks.mean(),orig=o,perm=e,delta=o-e,mc=sample.mean(),mc_se=sample.std(ddof=1)/np.sqrt(1000),budget=sum(ks),reason='')
 detail={(m,u):comp(u,m)for m in MODELS for u in units}
 gen=np.random.Generator(np.random.PCG64(446))
 cache={}
 def sample(us):
  key=tuple(us)
  if key in cache:return cache[key]
  ct=np.zeros((10000,len(us)),dtype=int)
  for ent in ('low','high'):
   ix=[i for i,u in enumerate(us) if units[u]['stratum']==ent]
   if ix:ct[:,ix]=gen.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=10000)
  cache[key]=ct
  return ct
 def nums(rs):
  return np.array([sum(float(x[k]) for x in rs)for k in ['output','seconds','decode_s','ttft']]+[len(rs)])
 def rate(t,e2e=False):
  return t[...,0]/t[...,1] if e2e else (t[...,0]-t[...,4])/t[...,2]
 def online(rs):
  a=rs[0]['method'];n=nums(rs)
  stop=sum(r['stop']=='stop' for r in rs)
  meta=dict(requests=len(rs),eos=stop,cap=len(rs)-stop,output=int(n[0]),seconds=n[1],decode_s=n[2],ttft_ms=n[3]*1000/n[4],tok_s=rate(n),e2e=rate(n,True))
  if a==AR:return meta
  total=lambda k:sum(int(x[k]) for x in rs)
  nr=total('rounds');off=total('verifies')-nr
  hist=np.sum([list(map(int,x['hist'].split()))for x in rs],axis=0)
  assert nr==hist.sum() and nr
  return dict(**meta,rounds=nr,nonemitting=off,mean_k=total('proposed')/nr,L=total('accepted')/nr,delivered=(n[0]-n[4])/nr,ms=1000*n[2]/nr,checks_k=total('decisions')*1000/n[0],draft_k=total('proposed')*1000/n[0],sync_us=total('sync_ns')/nr/1000,switch_us=total('switch_ns')/nr/1000,raw_changed=total('changed'),**{'p'+str(i+1):h/nr for i,h in enumerate(hist)})
 mechanism=[];throughput=[];compare=[];budget=[];sensitivity=[];per_unit=[];macro=[];boots={}
 for m,d in itertools.product(MODELS,BANDS):
  us=sorted(u for u,t in units.items()if t['dataset']==d);good=[u for u in us if detail[m,u]['starts']];assert good
  vals=np.array([[detail[m,u][c]for c in ['starts','k','orig','perm','mc']]for u in good])
  for wt in ['prompt','start']:
   w=np.ones(len(good)) if wt=='prompt' else vals[:,0]
   _,k,o,e,mc=np.average(vals,axis=0,weights=w)
   bs=sample(good)*w
   bo,be=(bs@vals[:,2:4]/bs.sum(1,keepdims=True)).T
   mechanism.append(dict(model=m,dataset=d,weight=wt,n_units=len(good),empty=16-len(good),starts=int(vals[:,0].sum()),excluded=sum(detail[m,u]['tail']for u in us),k=k,perm_k=k,accepted=o-1,perm_accepted=e-1,original=o,permuted=e,delta=o-e,**ci(bo-be),gain=100*(o/e-1),**{'rel_'+x:y for x,y in ci(100*(bo/be-1)).items()},per100=100*o/k,perm_per100=100*e/k,mc=mc,mc_diff=mc-e))
  mat={};metrics={};ct=sample(us)
  for a in ARMS:
   rs=[x for u in us for x in grouped[m,u,a]]
   mat[a]=np.array([nums(grouped[m,u,a]) for u in us])
   o=online(rs);metrics[a]=o
   throughput.append(dict(model=m,dataset=d,method=a,**o,xAR=o['tok_s']/metrics[AR]['tok_s']))
  for u in us:
   x=detail[m,u]
   win={a:rate(nums(grouped[m,u,a])) for a in ARMS}
   per_unit.append(dict(**x,**win,online_gain=100*(win[FT]/win[SH]-1)))
  for b in [SH,FX,ST,AR]:
   for e2 in [False,True]:
    F=mat[FT];H=mat[b]
    point=rate(F.sum(0),e2)/rate(H.sum(0),e2)
    vals=rate(ct@F,e2)/rate(ct@H,e2)
    boots[m,d,b,e2]=(point,vals)
    diff=rate(F,e2)-rate(H,e2)
    compare.append(dict(model=m,dataset=d,metric='e2e' if e2 else 'decode',baseline=b,pct=100*(point-1),**ci(100*(vals-1)),wins=int(sum(diff>0)),ties=int(sum(diff==0)),losses=int(sum(diff<0))))
  f,s=metrics[FT],metrics[SH]
  budget.append(dict(model=m,dataset=d,dk=f['mean_k']-s['mean_k'],tv=.5*sum(abs(f[f'p{j}']-s[f'p{j}'])for j in range(1,16)),draft_k_delta=f['draft_k']-s['draft_k'],dL=f['L']-s['L'],delivery_delta=f['delivered']-s['delivered'],round_pct=100*(f['ms']/s['ms']-1),delivery_pct=100*(f['delivered']/s['delivered']-1)))
  for label in ['446','447','448',FT,SH]:
   pairs=[(u,r) for u in us for r in range(3) if (idx[m,u,FT,r]['seed'] if label.isdigit() else idx[m,u,FT,r]['first_arm'])==label]
   assert len(pairs)==(16 if label.isdigit()else 24)
   F,H=[nums([idx[m,u,a,r]for u,r in pairs])for a in [FT,SH]]
   sensitivity.append(dict(model=m,dataset=d,group=('seed_' if label.isdigit() else 'first_')+label,n=len(pairs),full=rate(F),shuffle=rate(H),gain=100*(rate(F)/rate(H)-1),e2e_gain=100*(rate(F,1)/rate(H,1)-1)))
 for m,b,e2 in itertools.product(MODELS,[SH,FX,ST,AR],[False,True]):
  (x,xb),(y,yb)=[boots[m,d,b,e2]for d in BANDS]
  macro.append(dict(model=m,baseline=b,metric='e2e' if e2 else 'decode',pct=100*(math.sqrt(x*y)-1),**ci(100*(np.sqrt(xb*yb)-1))))
 # Uniform schema, regardless of order.
 throughput=[{k:r.get(k,'') for k in throughput[1]}for r in throughput]
 return dict(mechanism=mechanism,online=throughput,paired=compare,budget=budget,sensitivity=sensitivity,per_unit=per_unit,macro=macro)
def tables(result):
 out={}
 def fmt(x):return f'{x:.3f}' if x!='' else '--'
 def signed(x):return f'{x:+.3f}'
 def ci(r,sim=False):
  k='_sim' if sim else ''
  return f"[{r['lo'+k]:+.3f}, {r['hi'+k]:+.3f}]"
 def state(r,sim=False):
  k='_sim' if sim else ''
  return '正向' if r['lo'+k]>0 else '负向' if r['hi'+k]<0 else '证据不足'
 def md(labels,values):
  return ['| '+' | '.join(labels)+' |','|'+'---|'*len(labels)]+['| '+' | '.join(map(str,row))+' |' for row in values]+['']
 def tex(name,title,labels,values):
  t=[r'\begin{table*}[htbp]',r'\centering',r'\caption{'+title+r'}',r'\label{tab:p01-'+name+r'}',r'\small',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{@{}l'+'r'*(len(labels)-1)+r'@{}}',r'\toprule',' & '.join(labels)+r' \\',r'\midrule']
  for row in values:t.append(' & '.join(map(str,row))+r' \\')
  t.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table*}'])
  out[name+'.tex']=('\n'.join(t)+'\n').encode()
 a=[r for r in result['mechanism']if r['weight']=='prompt'];b=[r for r in result['paired'] if r['metric']=='decode' and r['baseline']==SH]
 assert len(a)==len(b)==4
 lead=['# P0-1 动态选深机制核验','','本地单张 RTX 4090，物理 GPU 0，TP1、batch 1。Qwen3.5-9B 和 4B 按顺序执行。本轮使用已曝光的 SPEED-Bench 开发题，两个模型共用 32 题。结论限定于该面板。','',
       '## 核心结果','','A 的正值表示在同一道题、同一批 FORCE15 前缀和完全相同的草稿预算下，原始分配每轮多交付了 token。B 的正值表示包括控制开销的自然解码快于跨折打乱计划。','']
 rows=[]
 for x,y in zip(a,b):
  assert (x['model'],x['dataset'])==(y['model'],y['dataset'])
  rows.append([x['model'],x['dataset'],signed(x['delta']),ci(x),ci(x,True),signed(y['pct']),ci(y),ci(y,True)])
 lead+=md(['模型','输入','A 交付差','95%','99.375%','B 解码增益 %','95%','99.375%'],rows)
 for x,y,z in zip(a,b,result['budget']):
  lead.append(f"- {x['model']} {x['dataset']}，等预算交付差为 {signed(x['delta'])}，线上增益为 {signed(y['pct'])}%。按同时区间判断，前者{state(x,True)}，后者{state(y,True)}。线上平均深度差 {signed(z['dk'])}，分布总变差 {fmt(z['tv'])}。")
 lead+=['','主指标按整题高低熵分层配对 Bootstrap 10,000 次，PCG64 种子 446。三个配对遍次和同题所有起点始终一起移动。Bonferroni 同时区间覆盖两个主指标的八格。在线区间以冻结的校准池和计划为条件，未计入重新采集校准题的波动。跨零表示证据不足，不证明等价。','']
 amain=[[x['model'],x['dataset'],x['n_units'],x['starts'],x['excluded'],fmt(x['k']),fmt(x['perm_k']),fmt(x['accepted']),fmt(x['perm_accepted']),fmt(x['original']),fmt(x['permuted']),signed(x['delta']),ci(x),signed(x['gain'])]for x in a]
 tex('A','Paired depth allocation on FORCE15 prefixes. Within-prompt permutations preserve the entire depth histogram. Estimates weight prompts equally.',['Model','Input','Units','Starts','Tail',r'$k$',r'$k_{p}$',r'$L$',r'$L_{p}$',r'$D$',r'$D_{p}$',r'$\Delta D$',r'95\% CI',r'Gain (\%)'],amain)
 lead+=['## A · 严格等预算的单轮反事实','','原始深度来自逐步旁路 TAU40，L15 来自真实宽度 16 验证。只保留该轮开始时剩余超过 16 枚的起点。交付为 1 + min(k, L15)，包括目标补发。每题置换期望由深度和 L15 直方图精确求得，同时以 1,000 次题内打乱核验完整直方图及总预算。n=1 或深度恒定时保留零差，n=0 单列。','']
 lead+=md(['模型','档','题','起点','排除尾部','均 k','置换 k','接受','置换接受','交付','置换交付','交付差','95%','收益 %'],amain)
 lead+=md(['模型','档','空题数','每百枚交付','置换每百枚','起点加权交付差','加权 95%','打乱模拟均值','模拟减精确'],[[x['model'],x['dataset'],x['empty'],fmt(x['per100']),fmt(x['perm_per100']),signed(y['delta']),ci(y),fmt(x['mc']),signed(x['mc_diff'])]for x,y in zip(a,[r for r in result['mechanism']if r['weight']=='start'])])
 lead+=['每百枚采用题等权交付均值除以题等权草稿均值再乘 100。题级明细见 per_unit.csv。A 只描述这些共同前缀上的分配价值，没有串联反事实轨迹，也不据此估算 tok/s。','','## B · 自然生成计时','','同一题单，同卡 A1 校验，非思考贪心、自然 EOS 或 4,096 枚上限。先独立采集每题 FULL40 校准轨迹。同模型、同长度和同熵的其他三折六题生成该题的深度池。种子 446、447、448 逐池无放回打乱。真实草稿链逐枚生成，读回预测后才按计划覆盖继续或锁定动作。末枚无多余判断。','']
 for m in MODELS:
  tb=[[x['dataset'],x['method'],x['requests'],f"{x['eos']}/{x['cap']}",*[fmt(x[z])for z in ['tok_s','e2e','xAR','ttft_ms','mean_k','L','delivered','ms','checks_k','sync_us','switch_us','draft_k']]] for x in result['online'] if x['model']==m]
  tex('B_'+m,'Qwen3.5-'+m+' natural generation. Throughput includes online control. Counts report all repeats.',['Input','Arm','Runs','EOS/Cap','Decode','E2E',r'$\times$AR','TTFT (ms)',r'$k$',r'$L$',r'$D$','ms/round','Reads/k',r'Wait ($\mu$s)',r'Switch ($\mu$s)','Drafts/k'],tb)
  lead+=['### Qwen3.5-'+m,'']+md(['输入','方案','次数','EOS/触顶','解码 tok/s','端到端 tok/s','AR 倍率','TTFT ms','均 k','接受/轮','交付/轮','ms/轮','判断/千枚','标量读回 µs/轮','切换 µs/轮','草稿/千枚'],tb)
 lead+=['解码为首包后总交付量除以首包后总时间，首包均为 1 枚。端到端含预填充。轮时用解码总时长除以有交付的验证轮数。读回含 CPU 等待，不能视作可单独移除的增量开销。A1 为本批 aligned2 普通解码。固定图的 9B 两档为 5/4，4B 为 5/5。STATIC40 仍支付完整预测和读回开销。FULL40 与 SHUFFLED 每题各三遍，其余各一遍。','','### FULL40 配对收益','']
 lead+=md(['模型','输入','对照','解码 %','95%','端到端 %','95%','解码胜/平/负'],[[x['model'],x['dataset'],x['baseline'],signed(x['pct']),ci(x),signed(y['pct']),ci(y),f"{x['wins']}/{x['ties']}/{x['losses']}"]for x,y in zip(result['paired'][::2],result['paired'][1::2])])
 lead+=md(['模型','两档等权对照','解码 %','95%','端到端 %','95%'],[[x['model'],x['baseline'],signed(x['pct']),ci(x),signed(y['pct']),ci(y)]for x,y in zip(result['macro'][::2],result['macro'][1::2])])
 lead+=['两档综合用吞吐比几何平均。胜负按同题三遍合并后比较。下表中 Δ 为 FULL40 减 SHUFFLED，TV 为深度直方图总变差距离。','']
 lead+=md(['模型','档','Δk','TV','Δ草稿/千枚','Δ接受','Δ交付','交付变化 %','轮时变化 %'],[[r['model'],r['dataset'],signed(r['dk']),fmt(r['tv']),signed(r['draft_k_delta']),signed(r['dL']),signed(r['delivery_delta']),signed(r['delivery_pct']),signed(r['round_pct'])]for r in result['budget']])
 lead+=['线上深度分布由实际消耗的计划前缀决定。不同深度也会改变后续起点与验证轮数。交付变化和轮时变化共同决定吞吐，不能把 B 的全部差异归因于等预算下的分配。完整深度占比与原动作覆盖次数见 online.csv。','','### 种子与先后顺序','']
 lead+=md(['模型','档','子集','对数','FULL40','SHUFFLED','解码增益 %','端到端增益 %'],[[r['model'],r['dataset'],r['group'],r['n'],fmt(r['full']),fmt(r['shuffle']),signed(r['gain']),signed(r['e2e_gain'])] for r in result['sensitivity']])
 lead+=['顺序分组用于诊断，和种子结果不相加。受控模型、动作、计时和复核信息见 audit.json。64 条 A1、512 条投机计时、64 条强制链和 64 条独立校准均来自本批，资格与预热不计。逐 token 检查针对 aligned2 A1，不推断与未对齐框架 A0 完全一致。','']
 out['REPORT.md']=('\n'.join(lead)+'\n').encode()
 return out
def replay(build=False):
 if not build:
  for line in (D/'CHECKSUMS.sha256').read_text().splitlines():
   h,rel=line.split('  ',1);p=(D/rel).resolve();assert p.is_relative_to(D) and sha(p.read_bytes())==h
 rr=reduce();z=tables(rr)
 for name,values in rr.items():z[name+'.csv']=csvb(values)
 for fn,content in z.items():
  if build:(D/fn).write_bytes(content)
  elif fn.endswith('.csv'):
   given=list(read(fn));now=list(csv.DictReader(io.StringIO(content.decode())))
   assert len(given)==len(now)
   for a,b in zip(given,now,strict=True):
    assert a.keys()==b.keys()
    for k in a:
     if a[k]!=b[k]:assert math.isclose(float(a[k]),float(b[k]),rel_tol=1e-9,abs_tol=1e-9),(fn,k)
  else:assert (D/fn).read_bytes()==content,fn
 print('PASS 704 requests, 192 pairs, 64 permutations, cross-fold plans, intervals and rendered tables')
if __name__=='__main__':
 assert __debug__
 replay()

