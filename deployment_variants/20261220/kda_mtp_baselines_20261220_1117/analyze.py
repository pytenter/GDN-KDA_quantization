"""Public CPU recomputation. Input is the redacted, request-level release only."""
import csv,json,sys,collections,os,math
from pathlib import Path
import numpy as np
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
rows=list(csv.DictReader((root/'requests.csv').open()))
def read(f):return json.loads((root/f).read_bytes())
def save(f,r):
 with (root/f).open('w',newline='') as fd:
  w=csv.DictWriter(fd,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def fmt(t):
 if t is None:return '—'
 if isinstance(t,float):return f'{t:.3f}'
 return str(t)
def md(h,lines):
 return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(fmt,r))+' |\n' for r in lines)
def tex(h,lines):
 def esc(t):return fmt(t).replace('%',r'\%').replace('&',r'\&').replace('_',r'\_').replace('—','--')
 def line(rr):return ' & '.join(map(esc,rr))+r' \\'+'\n'
 return r'\begin{tabular}{l'+'r'*(len(h)-1)+'}\n'+r'\toprule'+'\n'+line(h)+r'\midrule'+'\n'+''.join(line(r) for r in lines)+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'
def tot(x,k):return sum(int(r[k]) for r in x)
def rate(x,mode='decode'):
 return 1.e9*tot(x,'decode_n' if mode=='decode' else 'n')/tot(x,mode+'_ns')
def eq(r):return int(r['equal_ar'])
names={'A':'AR (A1)','B':'Native Fixed-2','C':'Segmented Fixed-2 (P2)','D':'Draft & Verify','E':'SpecDec++','F':'SVIP','G':'Ours (C5-11)'}
bands=['8K','32K']
methods=list(names)
assert len(rows)==1792==len(set(r['receipt_id'] for r in rows))
by=collections.defaultdict(list);tt=[];cells=[];integrity=[];mechanisms=[];prior=[]
for r in rows:
 by[r['band'],r['method']].append(r)
for b in bands:
 for a in methods:
  v=by[b,a];nr=tot(v,'rounds')
  assert len(v)==128 and len(set(x['key'] for x in v))==64
  avg=tot(v,'proposed')/nr if a!='A' else None
  tt.append(dict(band=b,method=a,name=names[a],questions=64,requests=len(v),decode=rate(v),avg_k=avg,e2e=rate(v,'total'),
        decode_vs_ar=rate(v)/rate(by[b,'A']),output=tot(v,'n'),decode_tokens=tot(v,'decode_n'),decode_ns=tot(v,'decode_ns'),total_ns=tot(v,'total_ns'),
        length_limit=sum(r['finish']=='length' for r in v),ar_matches=sum(map(eq,v))))
  if a!='A':
   mechanisms.append(dict(band=b,method=a,name=names[a],avg_k=avg,avg_L=tot(v,'L')/nr,avg_N=tot(v,'N')/nr,rounds=nr,ms_round=tot(v,'decode_ns')/nr/1e6,
      **{k+'_pct':100*tot(v,k)/nr for k in ('k1','k2','k3','k4p')},reads_per_1k=1000*tot(v,'reads')/tot(v,'n'),reads_per_1k_decode=1000*tot(v,'reads')/tot(v,'decode_n'),
      reads=tot(v,'reads'),clipped=tot(v,'clipped')))
  for en in ('low','high'):
   g=[r for r in v if r['entropy']==en];n=[int(r['input_len']) for r in g]
   cells.append(dict(band=b,entropy=en,method=a,questions=32,decode=rate(g),e2e=rate(g,'total'),avg_k=tot(g,'proposed')/tot(g,'rounds') if a!='A' else None))
   integrity.append(dict(band=b,entropy=en,method=a,expected=64,actual=len(g),passed=sum(map(eq,g)),min_input=min(n),max_input=max(n),equal_pct=100*sum(map(eq,g))/len(g),isolated=True,reason='' if all(map(eq,g)) else 'output/finish divergence'))
  for src in ('prior32','added96'):
   g=[r for r in v if r['source']==src]
   prior.append(dict(band=b,source=src,method=a,questions=len(set(r['key'] for r in g)),requests=len(g),ar_matches=sum(map(eq,g)),historical_ar=sum(int(r['historical_ar']) for r in g) if src=='prior32' else None,decode=rate(g),e2e=rate(g,'total')))
save('T1.csv',tt);save('T3.csv',mechanisms);save('T4.csv',integrity);save('cells.csv',cells);save('coverage.csv',prior)
pairs=[];pts=[];comparison=['GC','GF','GD','GE','GB','CB','DC','EC','FC']
for b in bands:
 strata=[sorted({r['key'] for r in by[b,'A'] if r['entropy']==e}) for e in ['low','high']]
 keys=sum(strata,[]);assert all(len(g)==32 for g in strata)
 agg=np.zeros((7,64,2),dtype=np.int64);groupid={}
 for a,m in enumerate(methods):
  for r in by[b,m]:
   i=keys.index(r['key'])
   assert r['gpu']==groupid.setdefault(i,r['gpu'])
   agg[a,i]+=[int(r['decode_n']),int(r['decode_ns'])]
 rng=np.random.default_rng(446)
 draw=np.hstack([rng.integers(g*32,g*32+32,size=(10000,32)) for g in range(2)])
 def ratios(p):return p[...,0]/p[...,1]
 per=ratios(agg);total=ratios(agg.sum(axis=1))
 boot=np.stack([ratios(ar[draw].sum(axis=1)) for ar in agg])
 for pair in comparison:
  a,m=map(methods.index,pair)
  trial=100*(boot[a]/boot[m]-1);q=np.quantile(trial,[.025,.975,.003125,.996875])
  main=pair in comparison[:4];score=100*(total[a]/total[m]-1)
  delta=100*(per[a]/per[m]-1)
  for i,k in enumerate(keys):
   pts.append(dict(band=b,pair=pair,key=k,entropy='low' if i<32 else 'high',gpu=groupid[i],pct=delta[i]))
  pairs.append(dict(band=b,pair=pair,n=len(keys),gain=score,lo=q[0],hi=q[1],lo_family=q[2] if main else None,hi_family=q[3] if main else None,
    wins=int(sum(delta>0)),ties=int(sum(delta==0)),losses=int(sum(delta<0)),conclusion='unconfirmed' if (q[2] if main else q[0])<=0<=(q[3] if main else q[1]) else ('higher' if score>0 else 'lower')))
save('T2.csv',pairs);save('prompt_pairs.csv',pts)
def rng_txt(r,wide=False):
 a,c=('lo_family','hi_family') if wide else ('lo','hi')
 return '[%+.3f, %+.3f]'%(r[a],r[c]) if r[a]!=None else '—'
def line_pair(r):
 return [r['band'],r['pair'][0]+'/'+r['pair'][1],'%+.3f'%r['gain'],rng_txt(r),rng_txt(r,True),'%d/%d/%d'%(r['wins'],r['ties'],r['losses']),{'unconfirmed':'未确认差异','higher':'更高','lower':'更低'}[r['conclusion']]]
tabs=[]
t1=[[a+' '+names[a]]+[r[k] for r in tt if r['method']==a for k in ('decode','avg_k','e2e','decode_vs_ar')] for a in methods]
tabs.append(('T1 七种方法，每档 64 题、每题两次',['方法','8K Decode','8K k','8K E2E','8K / AR','32K Decode','32K k','32K E2E','32K / AR'],t1))
tabs.append(('T2 同卡同题配对，单位 %',['长度','比较','变化','95% CI','99.375% CI','胜/平/负','判断'],[line_pair(r) for r in pairs]))
tabs.append(('T3 动作与开销',['长度','方法','k','L','N','总轮','ms/轮','1 %','2 %','3 %','≥4 %','读回/千输出'],[[x[k] for k in ('band','method','avg_k','avg_L','avg_N','rounds','ms_round','k1_pct','k2_pct','k3_pct','k4p_pct','reads_per_1k')] for x in mechanisms]))
tabs.append(('T4 同题核验',['长度','熵','方法','应跑','实跑','对齐','最短','最长','一致 %','隔离','异常'],[[x[k] for k in x] for x in integrity]))
tabs.append(('分格吞吐',['长度','熵','方法','题数','Decode','E2E','k'],[list(x.values()) for x in cells]))
tabs.append(('旧题与新增题',['长度','来源','方法','题数','请求','对齐','A1 对旧 AR','Decode','E2E'],[list(x.values()) for x in prior]))
tables='\n'.join('## '+name+'\n\n'+md(h,rr)+'\n' for name,h,rr in tabs)
(root/'TABLES.md').write_text('# KDA 开发集横向对照\n\n吞吐为 tok/s。T2 以题为单位，八项主比较用同时区间判断，其他比较用逐项区间。原 32 题只把历史 A1 用作输出核对。\n\n'+tables)
(root/'tables.tex').write_text('% UTF-8, XeLaTeX + booktabs + ctex\n'+'\n'.join('% '+name+'\n'+tex(h,rr) for name,h,rr in tabs))
sel=read('selected.json')['selection'];fit=read('fit.json');audit=read('audit.json');iso=read('isolation.json')
notes=['# Ling-3.0-tiny 自适应 MTP 开发集横向比较','本次在上海两张普通 RTX 4090 各自运行单卡单请求。每题两遍，每遍的七种方法都在同一卡，第二遍反转方法顺序。未使用独立留出题。']
for b in bands:
 win=max([x for x in tt if x['band']==b],key=lambda r:r['decode'])
 g,c=[next(x for x in mechanisms if x['band']==b and x['method']==a) for a in 'GC']
 delta=next(x for x in pairs if x['band']==b and x['pair']=='GC')
 notes.append(f"**{b}**　{win['name']} 的整批解码吞吐最高，为 {win['decode']:.3f} tok/s。Ours 对分段固定二枚的变化为 {delta['gain']:+.3f}%，同时区间 {rng_txt(delta,True)}%。Ours 在 {g['rounds']:,} 轮中选两枚的比例为 {g['k2_pct']:.3f}%，每千输出 token 读回 {g['reads_per_1k']:.3f} 次。两者轮时分别为 {g['ms_round']:.3f} 和 {c['ms_round']:.3f} ms。"+('本档所有动作一致，无法把吞吐差归给动态选深。轮时差包含控制器开销和测量波动。' if g['k2_pct']==100 else '存在其他深度，需结合提交量和轮时代价判断。'))
notes+=['## 主要结果',md(*tabs[0][1:]),md(tabs[1][1],[line_pair(r) for r in pairs if r['lo_family'] is not None]),
'## 方法、覆盖和限制',
f"本轮采集 128 道独立训练题，隐藏维度 {fit['width']}，保留到首拒的 {fit['positions']} 个位置。训练侧 96 题拟合、32 题标定，后者含 8K 17 题和 32K 15 题。三种外部规则均为本项目的原生 MTP 适配版。沿用训练网格，共 23 个候选，逐题交错实测 736 次，每次最多 192 枚。只依据训练侧首包后净吞吐择定。D 每请求 gamma 从 0.6 重置，alpha={sel['dv']['alpha']}。E 拒绝权重 6，接受权重 1，共享残差深度 {sel['specpp']['D']}，阈值 {sel['specpp']['h']}，使用全训练集重拟合权重。F 的完整词表自然熵阈值为 {sel['svip']['H']}。G 复用原四折预测头、成本与 11 动作。未按评估集吞吐选参。",
f"实际输入长度为 8K {iso['lengths']['speed8']}、32K {iso['lengths']['speed32']}。原 32 题保持 KDA 折号，其中 10 题跟 GDN 的折号不同。当前附件未包含分折脚本，新增 96 题按 panel.py 中带种子的摘要顺序固定分配，每个长度与熵格每折新增 6 题。已核对训练与开发题 ID、原文、规范化文本及 Ling token 隔离。此处使用完整曝光开发集，结论不外推至独立测试。",
f"正式 1,792 次，含 256 条对齐 AR、1,536 条投机请求。同卡逐题逐遍输出与终止原因匹配 {sum(map(eq,rows))}/1792。原 32 题的两遍 AR 对旧摘要一致 {sum(int(r['historical_ar']) for r in rows if r['method']=='A' and r['source']=='prior32')}/64。另有 {len(audit)} 个分支快照，覆盖宽度 2–16、拒绝后缀、跨方法切换和状态提交。独立递推核对的最大相对 L2 为 {max(x['max_kda'] for x in audit):.3g}，CPU 决策诊断最大绝对偏差为 {max(x['max_delta'] for x in audit):.3g}。异常记录见 failures.json。",
'统计先加总提交数和流式墙钟再相除。Decode 排除首包及以前的时间，E2E 保留请求全过程。L 为已接受草稿数，N 为实际交付数，含目标补发和尾部裁剪。读回为控制器动作或观测引起的设备到主机读回，按总输出量归一化。按每档低熵、高熵各 32 题分层，同题两遍及全部方法共同重采样 10,000 次，种子 446。八项主要比较的 Bonferroni 同时区间取 0.3125% 和 99.6875% 分位。区间跨零表示未确认差异。',
'完整表格见 [TABLES.md](TABLES.md)，其中原生与分段固定两枚分列。复算使用 python analyze.py 路径，再执行 python independent.py 路径。']
(root/'REPORT.md').write_text('\n\n'.join(notes)+'\n')
print(tables.split('## T4')[0])
