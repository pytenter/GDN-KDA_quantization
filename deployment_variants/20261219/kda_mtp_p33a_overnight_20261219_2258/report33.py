"""Full matched samples for inferential comparisons, incomplete totals kept separate."""
from runner import read,put,rows,ids
from shared import write,save,stream
from pathlib import Path
from collections import defaultdict,Counter
import ledger as a
import os,json,sys,time,csv,numpy as np
out=Path('results');aa=out/'aa';aa.mkdir(exist_ok=True)
meta={r['key']:r for r in rows(out/'inputs.csv') if r['group']=='speed32'}
keys=sorted(meta)
def weights():
 rng=np.random.default_rng(321219);w=np.zeros((10000,16),int)
 for e in ['high','low']:
  ii=[i for i,k in enumerate(keys) if meta[k]['entropy']==e]
  w[:,ii]=rng.multinomial(8,[.125]*8,10000)
 return w
W=weights()
def dump(f,data):
 if data:
  t=f.with_suffix('.tmp');write(t,data);t.replace(f)
def safe(g,n):
 if not a.sealed(g,n):return None
 return a.load(g,n)
def units(g):
 tasks=a.plan(g);items=[];track=[];caches={};jobid=None
 def rounds():
  for z in tasks:
   name=z['task_id'];rname=name if g!='replay' else z['block']+'-'+z['key']+'-'+z['pos']
   if rname not in caches:
    caches.clear()
    d=safe(g,rname)
    if d and g=='replay':
     assert d['ok'] and d['prefix_sha']==z['prefix_sha']
     d={x['task_id']:x for x in d['branches'] if x['kind']=='wall'}
    caches[rname]=d
   d=caches[rname];method=z['method']
   stage=('aa_'+z['session'] if g=='aa' else 'wave_'+z['wave'] if g=='natural' else 'replay_'+z['block'])
   passed=(Path('ops/ok')/stage).is_file()
   reason='sealed' if d and passed else 'awaiting engine closure' if d else 'not run / interrupted'
   track.append(dict(id=name,stage=stage,state=reason))
   if d is None or not passed:continue
   q=dict(task_id=name,block=z.get('block','AA'),method=z.get('arm_label',method),dispatch=method,key=z['key'],entropy=z['entropy'],fold=int(z['fold']),rep=int(z.get('rep',z.get('pass_id',0))),slot=int(z['slot']),session=z.get('session',''))
   if g=='replay':
    b=d[name];x=b['wall_ns']
    ns0=next(u['wall_ns'] for u in d.values() if u['rep']==b['rep'] and u['policy']=='P'+str(b['k']))
    q.update(N=b['N'],ns=x,rounds=1,extra=int(b['k']==3),accepted=b['L'],judgments=len(b['actions']),pos=int(z['pos']),prefix_sha=z['prefix_sha'],delta_ns=x-ns0,k=b['k'],obs=b['obs'],values=b['values'])
   else:
    assert d['task']==z and d['method']==method
    r=d['trace']['rounds']
    q.update(N=d['decode_n'],ns=d['decode_ns'],rounds=len(r),extra=sum(t['k']==3 for t in r),accepted=sum(t['L'] for t in r),judgments=sum(len(t['actions']) for t in r),n=d['n'],total=d['total_ns'],ttft=d['ttft_ns'],peak=d['trace']['peak'],load=d['pre'],end=d['finish']['type'],input_sha=d['input_sha'],output_sha=d['output_sha'],a1=True)
    yield {'task_id':name,'columns':['before','k','L','N','w','fold','target_launch','ext_w','obs','values','actions'],'data':[[t[k] for k in ['before','k','L','N','w','fold','target_launch','ext_w','obs','values','actions']] for t in r]}
   items.append(q)
 folder=aa if g=='aa' else out
 if g!='replay':save(folder/(g+'_rounds.jsonl.gz'),rounds())
 else:list(rounds())
 dump(folder/(g+'_cases.csv'),items)
 return items,track
def aggregate(data,g):
 def s(k):return sum(x[k] for x in data)
 n=s('N');ns=s('ns');r=s('rounds')
 x=dict(count=len(data),N=n,ns=ns,rounds=r,tps=n*1e9/ns,ms=ns/(r*1e6),delivery=n/r,add_rate=s('extra')/r,accept=s('accepted')/r,calls_1k=1000*s('judgments')/n)
 if g=='replay':x.update(control_us=s('delta_ns')/r/1e3)
 else:x.update(e2e=s('n')*1e9/s('total'),ttft_ms=s('ttft')/len(data)/1e6,peak_gib=max(t['peak'] for t in data)/2**30,capped=sum(t['end']=='length' for t in data))
 return x
def paired(sub,base,g,adjust):
 def matrix(data):
  u=np.zeros((16,3))
  for r in data:u[keys.index(r['key'])]+=[r['N'],r['ns'],r['rounds']]
  return u
 A=matrix(sub);B=matrix(base)
 def compare(wa,wb):
  n,t,r=wa.T;n0,t0,r0=wb.T
  return (n*t0/(t*n0)-1)*100
 d=compare(W@A,W@B);l,h=np.percentile(d,[2.5,97.5])
 a=A.sum(0);b=B.sum(0)
 est=compare(a,b);idx=np.arange(16)
 ci=dict(gain_pct=est,low95=l,high95=h,low_adj='',high_adj='',wins=int((compare(A,B)>0).sum()),prompts=len(A),round_saved_us=(b[1]/b[2]-a[1]/a[2])/1000,delta_rounds=a[2]-b[2],round_time_change_ms=(a[1]/a[2]-b[1]/b[2])*b[2]/1e6,extra_round_ms=(a[2]-b[2])*a[1]/a[2]/1e6)
 if adjust:ci['low_adj'],ci['high_adj']=np.percentile(d,[2.5/3,100-2.5/3])
 stats=[]
 for t in ('fold','rep','entropy','key'):
  for x in sorted({r[t] for r in sub}):
   def filt(data):return [r for r in data if (r[t]!=x if t=='key' else r[t]==x)]
   def rate(data):return aggregate(filt(data),g)['tps']
   stats.append(dict(by='omit' if t=='key' else t,group=x,gain_pct=100*(rate(sub)/rate(base)-1)))
 return ci,stats
def summarize(data,g):
 folder=aa if g=='aa' else out
 groups=defaultdict(list)
 for x in data:groups[x['block'],x['method']].append(x)
 table=[];pairs=[];sensitivity=[];partial=[]
 if g=='aa' and groups:
  groups['AA','P2pool']=groups['AA','A']+groups['AA','B']
 for (block,m),v in list(groups.items()):
  if not v:continue
  required=372 if g=='replay' else 32 if g=='natural' else 128 if m=='P2pool' else 64
  q=dict(block=block,method=m,**aggregate(v,g))
  if len(v)!=required:partial.append(q);continue
  table.append(q)
  controls=(['A'] if m=='B' else ['P2pool'] if m in ['C','D'] else []) if g=='aa' else ['P2','OF1',block+'_C0']
  for c in controls:
   u=groups.get((block,c),[])
   if c==m or len(u)!=(128 if c=='P2pool' else required):continue
   x,stat=paired(v,u,g,m=='LC_H4' and g=='natural')
   z=dict(block=block,method=m,control=c);pairs.append(dict(**z,**x))
   sensitivity.extend(dict(**z,**r) for r in stat)
 for suf,v in [('matrix',table),('paired',pairs),('sensitivity',sensitivity),('partial',partial)]:
  f=folder/(g+'_'+suf+'.csv')
  if v:dump(f,v)
  elif f.exists():f.unlink()
 if g=='aa' and data:
  strata=[]
  for t in ['session','slot','rep']:
   for x in sorted({r[t] for r in data}):
    for m in 'ABCD':
     v=[r for r in data if r[t]==x and r['method']==m]
     if v:strata.append(dict(by=t,group=x,arm=m,**aggregate(v,g)))
  dump(aa/'strata.csv',strata)
 return table,pairs,partial
def bootstrap_head():
 if not (out/'oof.jsonl.gz').exists() or (out/'head_ci.json').exists():return
 lab={x['prefix_sha']:int(x['L']) for x in rows(out/'labels.csv') if x['eligible']=='1' and int(x['L'])>=2}
 # Compute clustered AUC via per-prompt positive x negative Mann-Whitney matrices with half ties.
 def parts(m):
  vals=defaultdict(list)
  for x in stream(out/'oof.jsonl.gz'):
   if x[0]==m and x[3] in lab:vals[x[1],int(lab[x[3]]==3)].append(x[-1])
  U=np.zeros((16,16));V=U.copy()
  for i,k in enumerate(keys):
   p=vals[k,1]
   for j,v in enumerate(keys):
    n=np.sort(vals[v,0]);V[i,j]=len(p)*len(n)
    U[i,j]=.5*sum(np.searchsorted(n,p,side=s).sum() for s in ['left','right'])
  def q(m):return ((W@m)*W).sum(1)
  return U.sum()/V.sum(),q(U)/q(V)
 x,v=parts('LC_H4');y,w=parts('LC_C0')
 put(out/'head_ci.json',dict(metric='r3_AUROC',n=len(lab),H4=x,C0=y,difference=x-y,CI95=np.percentile(v-w,[2.5,97.5]).tolist()))
def table(t):
 if not t:return '尚无完整组。'
 return '\n'.join(['|块|方法|条数|tok/s|ms/轮|交付/轮|追加比例|','|---|---|---:|---:|---:|---:|---:|']+[f"|{x['block']}|{x['method']}|{x['count']}|{x['tps']:.3f}|{x['ms']:.3f}|{x['delivery']:.3f}|{x['add_rate']:.3%}|" for x in t])
def comparisons(t):
 return '\n'.join(f"- {x['method']} 相对 {x['control']} 为 {x['gain_pct']:+.3f}%，95% 区间 [{x['low95']:+.3f}, {x['high95']:+.3f}]%。"+(f"校正后 [{x['low_adj']:+.3f}, {x['high_adj']:+.3f}]%。" if x['low_adj']!='' else '') for x in t)
def produce():
 bundle={};manifest=[]
 for g in ('replay','natural','aa'):
  data,track=units(g);manifest+=track;bundle[g]=summarize(data,g)
 dump(out/'tasks.csv',manifest)
 bootstrap_head()
 failures=Path('ops/failures.jsonl')
 errors=failures.read_text().splitlines() if failures.exists() else []
 save(out/'failures.jsonl.gz',(json.loads(x) for x in errors))
 stat=read('status.json') if Path('status.json').exists() else {}
 counts=Counter(t['stage'].split('_')[0] for t in manifest if t['state']=='sealed')
 title=f"""# KDA P3.3a　32K 隐藏向量与第三枚草稿

状态 {stat.get('status','阶段报告')}。经引擎退出核验的同前缀计时 {counts['replay']}/13392，自然请求 {counts['wave']}/1024，独立 A/A {counts['aa']}/256。记录异常尝试 {len(errors)} 次，按任务 ID 去重。分阶段覆盖见 tasks.csv。未完成的组单列 partial，不参加完整组排名。
"""
 t,p,part=bundle['natural'];primary=[q for q in p if q['method']=='LC_H4']
 title+='\n## 主比较\n\n'+(comparisons(primary) or 'LC 两遍尚未核齐。')+'\n'
 pred='预测结果待生成。'
 if (out/'offline.csv').exists():
  top=[x for x in rows(out/'offline.csv') if x['mode']=='top45']
  head=read(out/'head_ci.json')
  title+='\n同样 45 次追加，'+ '，'.join(x['method']+' 命中 '+x['hits']+' 次' for x in top if x['method'] in ('LC_H4','LC_C0','OF1'))+'。\n'
  pred=f"条件子集有 {head['n']} 个起点。LC_H4 的 r3 AUROC 为 {head['H4']:.3f}，LC_C0 为 {head['C0']:.3f}，差 {head['difference']:+.3f}，95% 区间 [{head['CI95'][0]:.3f}, {head['CI95'][1]:.3f}]。\n\n"
  scores={(r['method'],r['metric']):float(r['auc']) for r in rows(out/'metrics.csv')}
  exe={r['method']:r for r in rows(out/'offline.csv') if r['mode']=='threshold'}
  pred+='|方法|第三枚 AUROC|条件头 AUROC|45 次命中|拼接 tok/s|追平 P2 的 µs/轮|\n|---|---:|---:|---:|---:|---:|\n'
  for x in top:
   m=x['method'];z=exe[m];r=scores.get((m,'r3'));rt='—' if r is None else f'{r:.3f}'
   pred+=f"|{m}|{scores[m,'s3']:.3f}|{rt}|{x['hits']}|{float(z['free_tps']):.3f}|{float(z['budget_P2_us']):.3f}|\n"
 choice='尚未完成独立复核，保留 P2，暂不选择新策略。'
 if stat.get('status')=='complete' and len(primary)==3:
  win=all(q['low_adj']>0 for q in primary)
  choice=('主候选通过三项校正比较，建议优先在新题上确认 LC_H4。' if win else '主候选未在三项校正区间中同时稳定胜出，建议保留 P2。')
  best=max((x for x in p if x['control']=='P2' and '_' in x['method']),key=lambda x:x['gain_pct'])
  choice+=f" 24 项中相对本块 P2 的最高点估计为 {best['method']}，{best['gain_pct']:+.3f}%。这是多次比较后的探索结果，存在选择偏差。"
  for x in primary:
   choice+=f"\n\n相对 {x['control']}，每轮省 {x['round_saved_us']:.3f} µs，轮数变化 {int(x['delta_rounds']):+d}。按对照轮数计算，轮时变化贡献 {x['round_time_change_ms']:+.3f} ms，轮数变化贡献 {x['extra_round_ms']:+.3f} ms。"
 title+='\n'+choice+'\n'
 report=title+'\n## 实际自然生成\n\n'+table(t)+'\n\n'+comparisons(p)+'\n\n## 预测能力\n\n'+pred+'\n\n## 控制开销与同前缀计时\n\n'+table(bundle['replay'][0])+'\n\n每个分支相对同期同深度预定 P2 或 P3 的额外时间见 replay_matrix.csv 的 control_us。拼接值仅用于分析控制预算。\n\n## 独立 A/A\n\n'+table(bundle['aa'][0])+'\n\n'+comparisons(bundle['aa'][1])+'\n\nA、B 均为 P2。C 为 DF0，D 为 OF1。区间跨零不能证明等效，不能用 A/A 偏差直接校正其他增益。\n\n## 结论与范围\n\n'+choice+'\n\n按高低熵各 8 题分层，10,000 次题级配对 bootstrap，种子 321219。自然吞吐按首个非空包后的总 token 除以总秒数。所有题均为已曝光 32K 开发题。原始向量和文本仅留授权实验机。\n'
 for path,s in [('SUMMARY.md',title),('REPORT.md',report)]:
  tmp=out/(path+'.tmp');tmp.write_text(s);tmp.replace(out/path)
 print(title)
if __name__=='__main__':produce()
