"""Build a Chinese Markdown report and a standalone offline HTML copy from checked receipts."""
import json,csv,math,statistics,datetime,html,re
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
def read(p):
 with open(p,encoding='utf-8-sig')as g:return list(csv.DictReader(g))
def rd(p):return json.loads(p.read_bytes())
D=root/'data'/'4B';T=root/'tables';P=T/'4B'
def comp(p):return {(int(x['cap']),x['scope'],x['reference'],x['metric']):x for x in read(p/'comparisons.csv')}
M={'4B':comp(P),'9B':comp(T/'9B'),'clock':comp(P/'common_clock')}
def result(s='all',b='SVIP',m='decode',c=4096,model='4B'):return M[model][c,s,b,m]
for model in ('4B','9B'):assert rd(T/model/'independent.json')['passed']
rates={(x['scope'],x['method']):x for x in read(P/'rates.csv')if x['cap']=='4096'}
env=rd(D/'environment.json');run=rd(D/'complete.json');pre=rd(D/'gate32.json')['counts']
allreq=read(D/'requests.csv');refs=[r for r in allreq if r['method']=='ar'];spec=[r for r in allreq if r['method']!='ar']
assert len(allreq)==224 and len(refs)==32 and len(spec)==run['matched']==192
q4=read(P/'selection.csv');q9=read(T/'9B/selection.csv');attempt=read(D/'attempts.csv')
assert all(r['a1']=='equal' for r in spec)
def pct(y):return f'{float(y):+.3f}%'
def num(y):return f'{float(y):.3f}'
def pair(a,b):return f'{a} / {b}'
def ci(r):return f"{pct(r['gain_pct'])} [{pct(r['lo95'])}, {pct(r['hi95'])}]"
def wins(x):return '/'.join(x[z]for z in ('wins','ties','losses'))
def tag(x):
 if float(x['lo95'])>0:return '区间全为正'
 if float(x['hi95'])<0:return '区间全为负'
 return '区间包含零'
def fmt(s):return {'all':'综合','low_8K':'低熵 8K','low_32K':'低熵 32K','high_8K':'高熵 8K','high_32K':'高熵 32K','CV4':'四档折外','First':'清单首选','CV15':'十五档折外'}.get(s,s.replace('_',' '))
parts=[]
def p(s):parts.append(s)
def tab(header,rr):
 data=[header]+[list(map(str,r))for r in rr]
 assert all(len(r)==len(header)for r in data)
 data.insert(1,[':---']+['---:']*(len(header)-1))
 p('\n'.join('| '+' | '.join(r)+' |'for r in data))
ss=['8K','32K','all']; groups=['low_8K','low_32K','high_8K','high_32K']
base=['SVIP','CV4'];methods=['A1','M1','SVIP','CV4','First']
caps=[512,1024,2048,4096]
p('# Qwen3.5-4B 自适应投机解码扩大复核')
p('## 1　同卡同题的主要结果')
tab(['输入','对照','M1 解码增益 [95% 区间]','端到端增益 [95% 区间]','解码胜/平/负'],[[fmt(s),fmt(b),ci(result(s,b)),ci(result(s,b,'e2e')),wins(result(s,b))]for s in ss for b in base])
p('主比较为 **最多 4,096 枚自然生成，M1 对 SVIP**。'+ '。'.join(f"{fmt(s)} 为 {pct(result(s)['gain_pct'])}，{tag(result(s))}"for s in ss)+'。折外四档固定对照的综合增益为 '+pct(result('all','CV4')['gain_pct'])+'，'+tag(result('all','CV4'))+'。')
p('两张 RTX 4090 合计 32 道开发题、224 条正式请求，每卡独立 16 题、112 条。192 条投机输出都已与各自同卡 A1 逐 token 比较，长度、停止原因和输出摘要一致。8K 和 32K 各 16 题，卡与卡分担不同题目。统计单位是题，同一道题产生的四个窗口共用一次生成。')
p('## 2　绝对吞吐和时间')
tab(['输入','方法','解码 tok/s','端到端 tok/s','平均 TTFT 秒','交付总数','解码秒','验证轮数'],[[fmt(s),fmt(m),num(r['decode_tps']),num(r['e2e_tps']),num(r['ttft_mean']),r['output'],num(r['decode_s']),r['rounds']or'—']for s in ss for m in methods for r in [rates[s,m]]])
p('绝对速率为该行总交付量除以总时间。解码扣除首个非空包和首包时间，端到端从提交算起，包含预填充。相对增益先在每个逻辑卡号和输入长度内分别汇总，再将各单元速率比等权几何平均。两列绝对速率相除可能与表 1 不同。')
tab(['卡与输入','M1 tok/s','SVIP tok/s','四档折外 tok/s','对 SVIP','对四档折外'],[[fmt(s),*[num(rates[s,m]['decode_tps'])for m in ['M1','SVIP','CV4']],*[pct(result(s,b)['gain_pct'])for b in base]] for s in ['GPU0_8K','GPU1_8K','GPU0_32K','GPU1_32K']])
tab(['输入','提示长度范围','实际输出均值','输出范围','EOS / 触顶','配对题数'],[[s,f"{min(it)}～{max(it)}",num(statistics.mean(ot)),f"{min(ot)}～{max(ot)}",pair(sum(x['stop']=='stop'for x in a),sum(x['stop']=='length'for x in a)),len(a)] for s in ss[:2] for a in [[x for x in refs if x['context']==s]] for it,ot in [(list(map(lambda x:int(x['input_tokens']),a)),list(map(lambda x:int(x['output_tokens']),a)))]])
p('## 3　输出窗口和熵组')
tab(['上限','输入','对 SVIP 解码','对折外固定解码','对 SVIP 端到端','对折外固定端到端'],[[c,fmt(s),*[pct(result(s,b,m,c)['gain_pct'])for m in ('decode','e2e') for b in base]] for c in caps for s in ss])
tab(['熵组与输入','对 SVIP [95% 区间]','胜/平/负','对四档折外 [95% 区间]','胜/平/负'],[[fmt(s),ci(result(s)),wins(result(s)),ci(result(s,'CV4')),wins(result(s,'CV4'))] for s in groups])
p('各上限均计首包。触及短窗口时收取首个达到或越过上限的完整轮时间，只计限额内的交付。提前结束用实际请求时钟，4,096 使用原始完整请求时间。512、1,024、2,048 是同一轨迹的截取，不能按四次独立复跑解释。逐项区间和胜负见 [全部比较](tables/4B/comparisons.csv) 和 [逐题配对](tables/4B/paired.csv)。')
p('## 4　深度、接受和每轮开销')
tab(['输入','方法','平均 k','平均 L','每轮交付','毫秒/轮','验证轮/千枚','读回/千枚','k≥4','k≥6','k≥8'],[[fmt(s),fmt(m),*[num(r[z]) for z in ('mean_k','mean_L','N_per_round','ms_per_round','verify_per_1k','reads_per_1k')],*[num(r['ge'+str(j)+'_pct'])+'%'for j in (4,6,8)]]for s in ss for m in ('M1','SVIP','CV4') for r in [rates[s,m]]])
p('k 是真实送验的草稿数，L 是首拒前接受草稿数。每轮交付含实际送出的补发或 bonus，受 EOS 和上限裁剪。读回仅统计控制器判断，不含引擎必要的验证同步。1～15 枚完整频数见 [rates.csv](tables/4B/rates.csv)。')
def diff(z):return pct((float(z)-1)*100)
tab(['输入','对照','M1 每轮交付变化','每轮时间变化','解码变化'],[[fmt(s),fmt(b),diff(r['delivery_ratio']),diff(r['round_ms_ratio']),pct(r['gain_pct'])] for s in ss+groups for b in base for r in [result(s,b)]])
p('在每个卡号和长度内，用解码交付总数、解码总秒数和有效轮数计算。对照使用完全相同的几何权重，已逐项核对 **吞吐倍数 = 每轮交付倍数 ÷ 每轮时间倍数**。读回等待与草稿计算可能重叠，未将等待时钟叠加到整轮，也不能把全部额外轮时归因于判断。')
p('## 5　折外固定基线')
def picked(table,s,base_,c=4096):
 a=[x for x in table if x['entropy']+'_'+x['context']==s and x['baseline']==base_ and x['cap']==str(c)and x['chosen']=='1']
 assert len(a)==4
 return ' / '.join(x['k']for x in sorted(a,key=lambda x:int(x['fold'])))
tab(['熵组与输入','允许深度','4B 四折所选 k','9B 四折所选 k','9B 十五档所选 k'],[[fmt(g),ks,picked(q4,g,'CV4'),picked(q9,g,'CV4'),picked(q9,g,'CV15')]for g,ks in zip(groups,['4–7','3–6','2–5','1–4'])])
p('每组每个输出窗口分四折，轮流在其余 6 题上按总解码交付量除以总解码秒数选 k，同分选短，只在留出的 2 题上计分。端到端沿用解码选出的 k。按清单 first_fixed_k 直接固定时，M1 的综合解码变化为 '+ci(result('all','First'))+'。四档折外基线只覆盖预定四档。原生逐档数据见 [native.csv](tables/4B/native.csv)，每一折的训练题和计分题见 [selection.csv](tables/4B/selection.csv)。')
p('## 6　与 9B 历史记录同题对照')
tab(['输入','对照','4B 解码','9B 解码','4B 端到端','9B 端到端'],[[fmt(s),fmt(b),*[ci(result(s,b,m,4096,u)) if u=='9B'or b!='CV15' else '未测' for m in ('decode','e2e') for u in ('4B','9B')]]for s in ss for b in ('SVIP','CV4','CV15')])
p('两种模型严格按相同 key、输入摘要、原折和逻辑卡号筛选。9B 是历史 P1 的 576 条记录，其中 544 条投机记录，不推定两轮使用同一物理卡。9B 与 4B 可有不同输出与停止位置。只比较各自对同模型基线的相对收益。9B 开发结果曾用于四档候选的设置，不能据此认定 4B 已覆盖全部最佳深度。')
tab(['窗口','4B 对 SVIP','9B 对 SVIP','4B 对四档','9B 对四档','9B 对十五档'],[[c,*[pct(result('all',b,'decode',c,u)['gain_pct'])for b in ('SVIP','CV4','CV15')for u in ('clock','9B')if b!='CV15'or u=='9B']]for c in caps])
p('上表专用于历史同口径核对。历史记录没有完整流式里程碑，故在提前截取时，两边都用截至跨界轮的调度器墙钟之和。若在上限内结束，按请求实测。9B 的 A1 在部分短窗口缺少对应计时，不用插值。4B 表 3 使用真实到包时钟。')
p('## 7　数据、计时和可复核性')
boot=rd(T/'draws.json')
v=rd(P/'independent.json')
seconds=run['finished']-min(datetime.datetime.fromisoformat(x['start_utc']).timestamp() for x in attempt if x['tag'].startswith('ar32'))
p(f"两卡从首个 A1 引擎启动至全部正式请求核验用时 {seconds/60:.3f} 分钟，包含引擎准备和切换。预检单列。成功 {len(allreq)}/224，正式重试 {len([x for x in attempt if x['tag'].startswith(('ar32','test32'))])-4}，输出分叉记录 {run['divergences']}。两个投机进程记录 {v['rounds']:,} 个有效轮，未交付的额外验证轮共 {sum(int(x['non_emitting'])for x in spec)}。")
p(f"按题配对 Bootstrap 的种子为 446。每次在熵组 × 输入长度 × 逻辑卡号的八层内各有放回抽取 4 题，所有方法和窗口一起移动。每次重新在折外选 k，保留重复权重。共生成 {boot['total']:,} 组，因训练折为空重抽 {boot['discarded']} 组，有效 {boot['kept']:,} 组。区间为逐比较双侧 95% 百分位区间，未做多重校正。独立脚本重新核对了 4B 的 {v['checked']['contrasts']} 个比较及其区间，另核对历史数据与统一时钟结果。")
times=read(P/'clock.csv')
tab(['窗口','请求数','流式解码减调度轮时总和，中位 ms','绝对差 P95 ms','绝对差最大 ms'],[[c,len(y),num(statistics.median(y)),num(sorted(map(abs,y))[math.ceil(.95*len(y))-1]),num(max(map(abs,y)))] for c in caps for y in [[float(r['delta_ms'])for r in times if int(r['cap'])==c]]])
p('调度器轮时起止于相邻两次产生交付的处理结束点。流式时钟在引擎外收到首包后开始，至跨界包或请求迭代结束。差值包含边界传递与收尾，不能拿它直接当草稿耗时。正式路径关闭分项 Event 和额外同步，保留真实控制判断、验证、提交和延伸。')
sel=env['stages']['test320']
p(f"设备为两张普通 RTX 4090，各自 TP1、batch 1。SGLang {sel['sglang']}，PyTorch {sel['torch']}，CUDA {sel['cuda']}，Triton {sel['triton']}。4B 后训练权重版本为 \x60{env['model_revision']}\x60。BF16 权重和完整 KV，24 个 GDN 层用 FP32 递归检查点，ReplaySSM 32 槽。原生 MTP 15 个映射张量与上轮校验一致。目标与草稿延伸均为 32 路 Split-KV，捕获宽度 2～16。关闭跨请求前缀缓存。最长提示 36,560，加上 4,096 个输出和 16 个验证位置为 40,672，未超过 40,750。")
p('A1 沿用 aligned2 单位置解码。M1 沿用 F1b、9B 线性价格、逐枚判断和两个补一枚开关，最大深度 15。SVIP 使用 svip-tuned，按完整词表自然熵严格大于 0.8623298687114018 触发，触发枚参与送验。固定组使用各自原生图。自然生成均关闭思考，贪心、top-k 1、seed 1，不忽略 EOS。')
p(f"预检覆盖 {pre['total']} 轮，其中首拒 {pre['first']}、部分接受 {pre['partial']}、全接受 {pre['full']}。覆盖 {pre['flush']} 次合并标志和 {pre['wrap']} 次环形基址回绕。CPU 与 GPU 的 M1、SVIP 分别核对 {pre['m1_checks']} 和 {pre['svip_checks']} 次判断。28 个 Split-KV 形状回归均通过。资格检查和预热均未进入正式统计。")
p('## 8　判断与边界')
note=root/'scripts/findings.md'
if note.is_file():p(note.read_text().strip())
p('这些结果来自已曝光的开发题，不能作为封存独立集的结论。只执行指定的 224 条正式请求，没有重训、重定价、追加深度或推送。')
p('[复算与复跑](REPRODUCE.md) · [正式请求](data/4B/requests.csv) · [逐轮记录](data/4B/rounds.csv.gz) · [对齐核验](data/4B/equivalence.csv) · [环境](data/4B/environment.json) · [异常记录](ANOMALIES.md) · [校验和](CHECKSUMS.sha256)')
md='\n\n'.join(parts)+'\n'
(root/'REPORT.md').write_text(md)
# Write flat, wide cross-model comparison data, allowing side-by-side reuse.
with (T/'scale_comparison.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(('cap','scope','reference','metric','basis','4B_pct','4B_lo','4B_hi','9B_pct','9B_lo','9B_hi'))
 for (c,s,b,m),row in M['9B'].items():
  if b=='A1':continue
  a=M['clock'].get((c,s,b,m),{})
  w.writerow([c,s,b,m,'full_request' if c==4096 else 'scheduler_if_cut']+[i.get(z,'')for i in (a,row)for z in ('gain_pct','lo95','hi95')])
def inline(s):
 s=html.escape(s)
 s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
 s=re.sub(r'\x60(.*?)\x60',r'<code>\1</code>',s)
 return re.sub(r'\[(.*?)\]\(([^() ]+)\)',r'<a href="\2">\1</a>',s)
def render(block):
 if block.startswith('# '):return '<h1>'+inline(block[2:])+'</h1>'
 if block.startswith('## '):return '<h2>'+inline(block[3:])+'</h2>'
 if block.startswith('| '):
  r=block.splitlines();z=[]
  for j,line in enumerate(r):
   if j==1:continue
   tag0='th' if j==0 else 'td'
   z.append('<tr>'+''.join(f'<{tag0}>'+inline(t.strip())+f'</{tag0}>'for t in line.strip('|').split('|'))+'</tr>')
  return '<div class="overflow"><table>'+''.join(z)+'</table></div>'
 return ''.join('<p>'+inline(u)+'</p>' for u in block.split('\n\n'))
css="""body{margin:0 auto;padding:30px 4%;max-width:1180px;color:#172c40;background:#fcfdfd;font:16px/1.75 system-ui,"PingFang SC",sans-serif}b,h2,a{color:#00605d}a{text-underline-offset:4px}h1{font-size:clamp(24px,4vw,38px);letter-spacing:-.04em;line-height:1.24;margin:1em 0}h2{font-size:22px;border-top:1px solid #b5ccca;padding-top:1.5em;margin-top:2em}code{font-size:.8em;overflow-wrap:anywhere}.overflow{overflow:auto;border:1px solid #d8e1e2;border-radius:10px;margin:20px 0;background:white}table{font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;font-size:14px;text-align:right;width:100%}td,th{padding:10px 12px;border-bottom:1px solid #e2e9e9}td:first-child,th:first-child{text-align:left}tr:nth-child(odd){background:#f2f7f6}th{background:#123747;color:white;text-align:inherit}small{color:#126863;font-weight:700;letter-spacing:.1em}svg{display:block;width:100%;min-width:700px;font-variant-numeric:tabular-nums;font-size:15px}svg text{fill:#193749}select{color:#135a5c;background:white;border:1px solid #a7bdb9;border-radius:6px;padding:5px;font-size:16px}aside{padding:15px 20px 0}tr:hover td{background:#e7f7ef}@media print{body{padding:1%;font-size:12px}td,th{padding:3px;font-size:9px}h2{break-after:avoid}table,svg{break-inside:avoid}.overflow{overflow:visible}}"""
chart="""<div class="overflow"><aside><b>按窗口查看 M1 增益和 95% 区间</b>　<select aria-label="输出上限" id="cap"><option>4096</option><option>2048</option><option>1024</option><option>512</option></select>　<select aria-label="吞吐口径" id="metric"><option value="decode">解码</option><option value="e2e">端到端</option></select></aside><svg aria-label="相对速率变化和置信区间" viewBox="0 0 950 336" id="plot"></svg></div>
<script>const data=ROWS, el=id=>document.getElementById(id);
function draw(){const rr=data.filter(r=>r.cap==el('cap').value&&r.metric==el('metric').value);
const lo=Math.min(-1,...rr.map(r=>+r.lo95)),hi=Math.max(1,...rr.map(r=>+r.hi95)),x=v=>194+490*(v-lo)/(hi-lo);
let out='';const line=(a,b,y,z,c,w)=>out+='<line x1="'+a+'" x2="'+b+'" y1="'+y+'" y2="'+z+'" stroke="'+c+'" stroke-width="'+w+'"/>';
const txt=(a,b,t)=>out+='<text x="'+a+'" y="'+b+'">'+t+'</text>';
line(x(0),x(0),25,316,'#748a99',1);txt(x(0)-7,19,'0%');
rr.forEach((r,i)=>{let y=50+i*48,c=r.reference=='SVIP'?'#007971':'#9c4d16';
txt(18,y+5,(r.scope=='all'?'综合':r.scope)+' · '+(r.reference=='SVIP'?'对 SVIP':'对四档折外'));
line(184,695,y,y,'#e3eceb',1);line(x(+r.lo95),x(+r.hi95),y,y,c,3);
out+='<circle r="6" cx="'+x(+r.gain_pct)+'" cy="'+y+'" fill="'+c+'"/>';
let f=v=>(+v>0?'+':'')+(+v).toFixed(3);
txt(704,y+5,f(r.gain_pct)+'% ['+f(r.lo95)+', '+f(r.hi95)+']');});
el('plot').innerHTML=out;}el('cap').onchange=el('metric').onchange=draw;draw();</script>""".replace('ROWS',json.dumps([result(s,b,m,c)for c in caps for m in ('decode','e2e')for s in ss for b in base]))
doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen3.5-4B｜M1 迁移复核</title><style>'+css+'</style><body><small>QWEN3.5-4B　 /　 MTP　 /　 32 道开发题　 /　 RTX 4090</small>'
for i,a in enumerate(parts):doc+=render(a)+(chart if i==3 else '')
(root/'REPORT.html').write_text(doc+'</body></html>')
print('Reports rebuilt')
