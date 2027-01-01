"""New batch only. CPU-only receipt integrity and supplemental tables after run_all exits."""
from pathlib import Path
from datetime import datetime
import json,csv,sys,statistics,collections,hashlib,math,re
if not __debug__:raise RuntimeError("Enable assertions")
r=Path(sys.argv[1]); base=r.parent;sh=r/'share'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def rows(p):
 with p.open(newline='',encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def fmt(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):+.3f}%'
def ratio(x,y):return str(x)+'/'+str(y)+' ('+fmt(100*int(x)/int(y))+'%)' if int(y) else '—'
def ci(z,a='lo95',b='hi95'):return '['+pct(z[a])+', '+pct(z[b])+']'
stages={'00_qual':176,'01_dev':2560,'02_holdout':2560}
site=read(r/'site.json'); tag=sha(r/'identity.json'); ids=site['devices']
lock=read(r/'selection.json')
assert sha(r/'01_dev/audited.json')==lock['dev_audit'] and sha(r/'dev_grid.csv')==lock['grid'] and tag==lock['tag']
assert len(set(ids))==2 and len(lock['choices'])==4
seen=set(); eligible=collections.Counter()
for stage,n in stages.items():
 if stage=='02_holdout' and len(sys.argv)==2: break
 folder=r/stage; proof=read(folder/'audited.json')
 assert proof['n']==n and proof['run_tag']==tag
 for g,m in enumerate(['9B','4B']):
  f=folder/f'gpu{g}.done.csv';assert sha(f)==proof['receipts'][f.name]
  recs=rows(f);assert len(recs)==n//2
  ar={}
  for z in recs:
   assert z['uuid']==ids[g] and z['model']==m and z['phase']==stage
   assert z['job_id'] not in seen and z['ids_equal']==z['audit_ok']=='1' and z['run_tag']==tag
   seen.add(z['job_id'])
   if stage!='00_qual':eligible['AR' if z['arm']=='ar' else 'SD']+=1
   if z['arm']=='ar': ar[z['unit']]=z
   ref=ar[z['unit']]
   assert all(z[k]==ref[k] for k in ('input_sha256','output_sha256','stop','output_tokens','decode_tokens'))
   if len(sys.argv)>2:
    p=r/z['raw'];assert sha(p)==z['receipt_sha256'];a=read(p)
    assert a['input_sha256']==z['input_sha256'] and a['output_sha256']==z['output_sha256']
    if z['arm']=='ar':ref['_raw']=a
    else:
     assert a['ids']==ref['_raw']['ids'] and a['finish']==ref['_raw']['finish']
     assert sha(p.parent.parent/'rounds'/p.name)==z['trace_sha256']==a['rounds_sha256']
grid=rows(r/'dev_grid.csv')
for key,k in lock['choices'].items():
 vals=[z for z in grid if z['model']+'/'+z['dataset']==key]
 assert len(vals)==15 and int(sorted(vals,key=lambda x:(-float(x['tps']),int(x['k'])))[0]['k'])==k
if len(sys.argv)==2:
 print('PRECHECK OK: 176 qualification, 2560 development, 4 locked depths');sys.exit(0)
dest=Path(sys.argv[2])
assert eligible==dict(AR=480,SD=4640) and len(seen)==5296
assert not list((r/'deploy').rglob('*.divergence.json'))
assert read(r/'QUEUE_AUDITED.json')==dict(n=5296,tag=tag,stages=stages)
assert read(r/'ANALYZED.json')==dict(share=sha(sh/'SHA256SUMS'),audit=sha(r/'QUEUE_AUDITED.json'))
assert read(sh/'protocol.json')['choices']==lock['choices']
tele=read(sh/'telemetry.json'); log=list(map(json.loads,(r/'logs/telemetry.jsonl').read_text().splitlines()))
throttle=list(csv.reader((base/'events_gpu.csv').read_text().splitlines(),skipinitialspace=True))
warn=[];peaks=[]
if not tele['samples'] or tele['multi_process_samples'] or tele['failures']:warn.append('共卡或采样记录需核对')
if any(len(x)!=11 for x in throttle):warn.append('频率标志采样失败')
for g,m in enumerate(['9B','4B']):
 ss=[y.split(',') for x in log for y in x.get('gpu',[]) if y.split(',')[0].strip()==str(g)]
 assert all(y[1].strip()==ids[g] for y in ss)
 mhz=[int(y[5]) for y in ss if int(y[3])>=90]
 flags=[y for y in throttle if len(y)==11 and y[1]==str(g)]
 med=statistics.median(mhz) if mhz else 0
 low=sum(x<med*0.95 for x in mhz);power=sum(y[6]=='Active' for y in flags);thermal=sum('Active' in y[7:] for y in flags)
 if not med or len(flags)<1 or thermal or power or low>0.01*len(mhz):warn.append(m+' 的频率或功耗需人工复查')
 peaks.append([g,m,tele['peak_mib'][str(g)],tele['max_temp'][str(g)],(str(min(mhz))+' / '+str(med)+' / '+str(max(mhz))) if mhz else '—',str(low)+'/'+str(len(mhz)),len(flags),power,thermal])
engines=list((r/'logs').glob('*-bench-g*.log'))
exits=[re.findall(r'^\d{4}-\d{2}-\d{2} [\d:]+ exit (-?\d+)\s*$',f.read_text(errors='replace'),re.M) for f in engines]
if len(engines)!=12 or any(c!=['0'] for c in exits):warn.append('检查引擎退出与重启记录')
events=list(map(json.loads,(r/'events.jsonl').read_text().splitlines()))
begin=datetime.fromisoformat((base/'start').read_text().splitlines()[0])
end=datetime.fromisoformat((base/'receipt').read_text().splitlines()[-1].split()[0])
zsha=sha(r/'DL8_4090_Results.zip')
d=collections.defaultdict(dict)
for x in rows(sh/'timings.csv'):
 if x['phase']=='02_holdout':d[x['model'],x['dataset'],x['arm']][x['unit']]=x
rates=rows(sh/'rates.csv');orders=rows(sh/'ordering.csv')
eff={(q['model'],q['dataset'],q['control'],q['clock']):q for q in rows(sh/'effects.csv')}
sens=rows(sh/'rb_cluster.csv')
by={(q['model'],q['dataset'],q['control'],q['order']):q for q in orders}
for (m,t,c,o),x in by.items():
 v=d[m,t,c];a=d[m,t,'single104']
 pick=[u for u in v if o=='all' or (int(a[u]['slot'])<int(v[u]['slot']))==(o=='DL_first')]
 assert len(pick)==int(x['n']) and int(x['wins'])==sum(int(a[u]['decode_tokens'])>0 and float(a[u]['decode_seconds'])<float(v[u]['decode_seconds']) for u in pick)
 assert math.isclose(float(x['gain_pct']),100*(math.fsum(float(v[u]['decode_seconds']) for u in pick)/math.fsum(float(a[u]['decode_seconds']) for u in pick)-1),abs_tol=1e-8)
for x in rates:
 v=d[x['model'],x['dataset'],x['arm']].values()
 assert len(v)==80 and int(x['capped'])==sum(e['stop']=='length' for e in v)
 if x['arm']=='ar':continue
 n=sum(int(e['rounds']) for e in v)
 for k0,k1,factor in [('proposed','depth',1),('decode_tokens','tokens_round',1),('decode_seconds','round_ms',1000)]:
  assert math.isclose(math.fsum(float(e[k0]) for e in v)*factor/n,float(x[k1]),abs_tol=1e-8)
out=[(sh/'REPORT.zh.md').read_text()]; put=out.extend
def row(*items):out.append('| '+' | '.join(map(str,items))+' |')
def table(title,cols):
 put(['','## '+title,'']);row(*cols.split(','));row(*(['---']*len(cols.split(','))))
table('逐题胜率、顺序分组和触顶','模型,任务,对照,解码增益,95% CI,端到端增益,胜率,DL 先测,DL 后测,触顶率')
for m in ['9B','4B']:
 for t in ['RB','AH']:
  for a in ['fixed_dev','svip-tuned']:
   v=by[m,t,a,'all'];z=eff[m,t,a,'decode'];u=d[m,t,a].values()
   row(m,t,a,pct(z['gain_pct']),ci(z),pct(eff[m,t,a,'e2e']['gain_pct']),ratio(v['wins'],v['eligible']),*[pct(by[m,t,a,k]['gain_pct']) for k in ('DL_first','DL_later')],ratio(sum(e['stop']=='length' for e in u),len(u)))
 for a in ['fixed_dev','svip-tuned']:
  z=eff[m,'GM',a,'decode'];row(m,'等权',a,pct(z['gain_pct']),ci(z),pct(eff[m,'GM',a,'e2e']['gain_pct']),'—','—','—','—')
table('RB 同渲染两条留题合簇复核','模型,相对 Fixed,95% CI,四项校正 CI')
for x in sens:row(x['model'],pct(x['gain_pct']),ci(x),ci(x,'lo_family4','hi_family4'))
table('各方法速度及轮次','模型,任务,执行方法,解码 tok/s,端到端 tok/s,平均深度,交付/轮,ms/轮')
for x in rates:row(x['model'],x['dataset'],x['actual_arm'],*[fmt(x[k]) if x[k] else '—' for k in ('decode_tps','e2e_tps','depth','tokens_round','round_ms')])
table('相对 Best Fixed 的解码增益拆解','模型,任务,每轮交付变化,每轮耗时变化,净增益')
for m in ['9B','4B']:
 for t in ['RB','AH']:
  z={x['arm']:x for x in rates if x['model']==m and x['dataset']==t}
  ratio1=lambda k:float(z['single104'][k])/float(z['fixed_dev'][k])
  row(m,t,pct(100*(ratio1('tokens_round')-1)),pct(100*(ratio1('round_ms')-1)),pct(100*(ratio1('tokens_round')/ratio1('round_ms')-1)))
table('遥测复核','卡,模型,峰值显存 MiB,最高温度 °C,高负载 MHz 最小 / 中位 / 最大,低于中位 95%,标志样本,功率限制,硬件或温控限制')
for p in peaks:row(*p)
put(['','高负载指利用率至少 90%。低频点只作筛查。标志每约 50 秒采样一次，可能漏掉短暂波动。', '','；'.join(warn) if warn else '未观察到明显持续限频、共卡或引擎异常退出。','',
 '## 验收','',f'启动至自动打包共 {end-begin}。资格 176 条，开发和留题各 2,560 条。480 条 AR 对应 4,640 条投机输出，逐 token、停止状态和逐轮摘要复核通过。', '',
 '两项任务来自先前已查看结果后的补充验证，留题不参与本次选深。区间仅反映给定 k 的题目抽样。两张卡的时间均独立测量，不合并 RTX 4090 D 旧主表。','',
 '结果包 SHA-256 为 `'+zsha+'`。'])
(dest/'REPORT.zh.md').write_text('\n'.join(out)+'\n')
summary=dict(checks_passed=True,requires_review=warn,stages=stages,ar=480,matched_sd=4640,selected=lock['choices'],wall=str(end-begin),telemetry=tele,clocks=peaks,zip_sha256=zsha)
(dest/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print('Extra checks passed',eligible,'flags',len(warn))

