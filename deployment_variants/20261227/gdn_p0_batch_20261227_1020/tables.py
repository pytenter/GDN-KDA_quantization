from pathlib import Path
import math,csv,json,sys
c=Path(__file__).resolve().parent
p=c.parents[2]/'results'/c.name
rows=[]
def read(f):return list(csv.DictReader(f.open()))
def f(x):return f'{float(x):.3f}'
def g(x):return f'{float(x):+.3f}%'
def line(x):rows.append('| '+' | '.join(str(v) for v in x)+' |')
def cols(names):
 rows.append('')
 line(names);line(['---']+['---:']*(len(names)-1))
def msg(t):rows.extend(['',t])
def ci(d):return f"{g(d['pct'])} [{g(d['low95'])}, {g(d['high95'])}]"
rows.append('# Qwen3.5 GDN　单请求与多请求结果汇总')
msg('两地各用普通 RTX 4090，单卡 TP1。下列数字为实测 tok/s。S 指 Snapshot，R 指 ReplaySSM。绝对速度按卡秒汇总。双卡配对变化取卡内比值的等权几何平均。不同机器或不同题单的绝对速度不做直接配对。')
msg('## 一　多请求 GSM8K')
msg('开发 104 题，测试 256 题，每题连续生成 256 枚，忽略 EOS。每档测三遍，按批内最后一条请求收到首包后实际交付的 token 计算纯解码吞吐。以下包含尾批，区间按卡分层，对完整批次配对重采样 10,000 次，三遍绑定。开发集只用于选 k。')
def ddata(d):
 rates={(x['stage'],int(x['B']),x['arm']):x for x in read(d/'rates.csv') if x['card']=='both' and x['repeat']=='all' and x['subset']=='all'}
 eff={(x['stage'],int(x['B']),x['contrast'],x['metric']):x for x in read(d/'effects.csv') if x['subset']=='all'}
 return rates,eff
def effz(d):return f"{g(d['delta'])} [{g(d['low'])}, {g(d['high'])}]"
msg('### 固定 3 枚，后端配对')
cols(['模型','batch','普通解码','Snapshot','ReplaySSM','R/S 变化与 95% 区间','R 平均活跃','R 轮时 ms'])
for m,src in (('9B','sh/P0_D_9B_D1'),('4B','local/P0_D_4B_final')):
 a,b=ddata(p/src)
 for n in sorted({i[1] for i in a if i[0]=='test' and i[2]=='R3'}):
  r=a['test',n,'R3'];z=b.get(('test',n,'R3/S3','decode'))
  line([m,n,*[a.get(('test',n,v),{}).get('decode','未满批') for v in ('A0','S3','R3')],effz(z) if z else '—',r['active'],r['ms']])
msg('9B 在 batch 13 下的 Snapshot 固定 3 枚实际最多同时推进 12 条，未计入同批对照。TAU40 的 Snapshot 需为每个状态槽预留 16 份快照，9B 的共同资格上限为 batch 3，4B 为 batch 10。ReplaySSM + TAU40 两模型均通过 batch 13 的资格检查。13 是本轮探测上限。')
for m,source in (('4B','local'),('9B','sh')):
 d=p/source/f'P0_D_{m}_final'
 if not (d/'freeze.json').exists():
  msg(f'### {m} 自适应对照待验收')
  msg('开发阶段已核验双卡完整的 97 个组合，含各档普通解码。表中仅列这些组合，不据此冻结 k。其余组合的状态见 [覆盖清单](sh/P0_D_9B_development/coverage.csv)。')
  dev={(int(x['B']),x['arm']):x['decode'] for x in read(p/'sh/dev_rates.csv')}
  cols(['batch','后端']+list(range(1,16)))
  for n in sorted({i[0] for i in dev}):
   for t in 'SR':
    line([n,t]+[dev.get((n,t+str(k)),'—') for k in range(1,16)])
  continue
 a,b=ddata(d)
 freeze=json.loads((d/'freeze.json').read_text())
 msg(f'### {m}　自适应与冻结固定深度')
 cols(['batch','后端','固定 k','固定 tok/s','TAU40 tok/s','解码变化与 95% 区间','端到端变化','TAU40 对固定 3'])
 for n in freeze['targets']:
  for arm in 'SR':
   k=freeze['scan'][str(n)][arm]['best']; key='best '+arm+'-TAU/'+arm+'-Fixed'
   if ('test',n,key,'decode') not in b:
    line([n,arm,k,'—','—','未配齐','—','—']);continue
   line([n,arm,k,a['test',n,arm+str(k)]['decode'],a['test',n,arm+'tau']['decode'],effz(b['test',n,key,'decode']),g(b['test',n,key,'e2e']['delta']),g(b['test',n,key.replace('best','common3'),'decode']['delta'])])
 cols(['batch','配置','端到端 tok/s','平均 k','接受','交付','轮时 ms','平均活跃','验证填充 %','混合深度轮数','峰值分配 MiB'])
 for n in freeze['targets']:
  for arm in 'SR':
   k=freeze['scan'][str(n)][arm]['best']
   for tag in [arm+str(k),arm+'tau']:
    x=a.get(('test',n,tag))
    if x:line([n,tag]+[x[t] for t in ('e2e','k','L','N','ms','active','pad_pct','mixed','peak_alloc_mib')])
 msg('交互为 R 上的自适应倍率除以 S 上的自适应倍率再减 1。每轮交付和接受按活跃请求计算，耗时按整个批次计算。')
 cols(['batch','相对各自最佳的交互与 95% 区间','共同 k=3 的交互与 95% 区间','TAU40 下的 R/S 与 95% 区间'])
 for n in freeze['targets']:
  line([n]+[effz(b['test',n,tag,'decode']) if ('test',n,tag,'decode') in b else '—' for tag in ('best interaction','common3 interaction','best R-TAU/S-TAU')])
 msg(f'### {m}　开发集固定深度扫描')
 cols(['batch','后端','最优 k']+list(range(1,16)))
 for n in sorted(map(int,freeze['scan'])):
  for arm in 'SR':
   line([n,arm,freeze['scan'][str(n)][arm]['best']]+[a.get(('dev',n,arm+str(k)),{}).get('decode','—') for k in range(1,16)])
msg('## 二　上海单请求 SPEED-Bench')
msg('高熵 open_books 既有题单，每档 32 题，最多 4,096 枚，自然 EOS。先在独立开发题扫描 1～15，再同题反序配对。每一格交互的同时区间为 98.75%。')
for site,methods in [('sh',['AR','S-Fixed','S-TAU40','R-Fixed','R-TAU40']),('local',['AR','Fixed','SVIP','Hibana','TAU40'])]:
 r=p/'sh/P0_sh_results' if site=='sh' else p.parent/'gdn_p0c_hibana_20261226_1132/P0_local_results'
 a={(x['model'],x['task'],x['method']):x for x in read(r/'rates.csv')}
 b={(x['model'],x['task'],x['contrast'],x['metric']):x for x in read(r/'comparisons.csv')}
 if site=='local':
  msg('## 三　本地单请求跨任务对照')
  msg('4,480 条正式生成。短任务上限 1,024，长任务上限 4,096，自然 EOS。MT 双轮绑定。Hibana 是同一引擎中的在线选深适配。综合采用四基准等权几何平均，SPEED 的两档平分一个基准的权重。')
 for metric in ('decode','e2e'):
  msg('### '+('解码' if metric=='decode' else '端到端'))
  cs=['S gain','R gain','R/S TAU'] if site=='sh' else ['TAU/Fixed','TAU/SVIP','TAU/Hibana']
  cols(['模型','负载',*methods,*cs])
  for m in ['9B','4B']:
   for t in (['8K','32K'] if site=='sh' else ['MT','GSM','HE','8K','32K']):
    line([m,t]+[f(a[m,t,h]['tok_s' if metric=='decode' else 'e2e']) for h in methods]+[g(b[m,t,h,metric]['pct']) for h in cs])
  cols(['模型','四基准综合' if site=='local' else '两档综合']+[h+' 与 95% 区间' for h in cs])
  for m in ['9B','4B']:line([m,metric]+[ci(b[m,'Macro',h,metric]) for h in cs])
 if site=='sh':
  cols(['模型','输入','交互','校正下界','校正上界'])
  for m in ['9B','4B']:
   for t in ['8K','32K']:
    z=b[m,t,'interaction','decode']
    line([m,t,g(z['pct']),g(z['sim_low']),g(z['sim_high'])])
msg('单请求按题配对重采样 50,000 次。区间反映题目或批次间波动，不保证在不同模型、服务器或负载上复现。单请求自然结束与多请求固定输出实验的速度和增益均独立统计。')
Path(sys.argv[1]).write_text('\n'.join(rows)+'\n')
