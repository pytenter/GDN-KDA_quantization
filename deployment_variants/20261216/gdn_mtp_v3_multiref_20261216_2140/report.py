from common import *
import html,datetime,zipfile
names={k:v['name']for k,v in read(Y/'methods.json')['by_group']['speed8'].items()}
names.update(speed8='8K',speed32='32K',all='三源等权',ar='普通解码',online='在线',known='预知深度',equal='均分',shuffle='题内打乱',local4='局部打乱')
D=[];H=[]
rows=lambda f:list(csv.DictReader((Y/(f+'.csv')).open())) if (Y/(f+'.csv')).exists() else []
def fmt(v):
 if v is None or v=='':return '—'
 if v in names:return names[v]
 try:
  if str(v).isdigit():return str(v)
  return f'{float(v):.3f}'
 except (ValueError,TypeError):return str(v)
def para(t,l=0):
 D.append(('#'*l+' ' if l else '')+t)
 tag='h'+str(l) if l else 'p';H.append('<'+tag+'>'+html.escape(t)+'</'+tag+'>')
def table(heads,items):
 data=[heads.split()]+[[fmt(v)for v in row]for row in items]
 if len(data)==1:para('尚未取得两张卡的完整有效记录。');return
 md=['| '+' | '.join(r)+' |'for r in data];md.insert(1,'|'+'---|'*len(data[0]));D.append('\n'.join(md))
 H.append('<section><table>'+''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>'for v in row)+'</tr>'for row in data)+'</table></section>')
def cols(r,s):return [r[k]for k in s.split()]
def tab(h,s,t):table(h,[cols(x,s)for x in t])
def ci(r,x='ratio',lo='lo',hi='hi',unit=1):return f"{float(r[x])*unit:.3f} [{float(r[lo])*unit:.3f}, {float(r[hi])*unit:.3f}]"
def p0():
 para('表 1　为什么 32K 自然吞吐与同前缀结果相反',2)
 para('旧工程试点的 960 次自然请求逐条复算。A 用本轮有序概率、C9 成本和单级逐枚判断，C 是原 V3。每题合并三次重复。自然吞吐为去掉首包的总交付量除以对应总秒数。旧收据有相对时长、首包和逐轮输出边界，缺少绝对墙钟时间戳。')
 table('档位 A对照 A速度 对照速度 速度比及95%区间 题内速度项 时间权重项 胜/题数 相同输出/请求',[
 cols(r,'group b a_tps b_tps')+[ci(r),ci(r,'within','within_lo','within_hi'),ci(r,'wt','wt_lo','wt_hi'),r['wins']+'/'+r['n'],r['same']+'/'+r['count']]for r in rows('P0_pairs')])
 para('32K 上 A 在 16 题中赢了 10 题，逐题速度比中位数为 1.010。全量慢 17.850 tok/s，速度差和时间权重差都存在。时间权重同时受输出长度及速度影响。这个恒等分解只能描述差距。')
 case=[x for x in rows('P0_prompts')if x['group']=='speed32'and x['b']=='v3']
 tab('题号 A长度 C长度 首分叉 A速度 C速度 速度贡献 权重贡献 合计','key a_length b_length div ra rb within wt total',sorted(case,key=lambda t:float(t['total'])))
 para('037 和 065 两题中 C 的输出都到了上限，四元组重复占比约为 92.353% 和 76.985%。仅作事后敏感性分析，剔除这两题后 A/C 为 119.082/120.274 tok/s，差距缩到 0.991%。全量结果仍保留，两题不能替代质量判定。旧试点仅在 C 来源起点测到的 +1.450% 不能外推到整段自由生成。')
def matrix(prefix):
 tab('输入 来源 A F2 B C A-S4 调优SVIP 固定5 固定6','group source lean stats double v3 stride svip-tuned fixed5 fixed6',[dict(group=g,source=src,**{r['m']:r['tps']for r in t})for (g,src),t in groupby(rows(prefix+'_matrix'),'group','source').items()])
 if not rows(prefix+'_pairs_fork'):return
 table('档位 来源 候选 对照 倍数及95%区间 差值及95%区间 胜/平/负 共同输出前缀/比较数',[
 cols(r,'group source a b')+[ci(r),ci(r,'diff','dl','du'),'/'.join(cols(r,'wins ties loss')),r['common_output']+'/'+r['matched']]for r in rows(prefix+'_pairs_fork')if (r['source']=='all'and not r['b'].startswith('fixed')) or (r['a']=='lean'and r['b']in ('v3','svip-tuned'))])
 tab('输入 候选 对照 分解项 tok/s 下界 上界','group a b part tps lo hi',rows(prefix+'_diagonal'))
def generate():
 D.clear();H.clear()
 receipt=read(Y/'recheck.json')
 para('Qwen3.5-9B  ·  自适应 MTP 多轨迹工程试点',1)
 para('更新于 '+datetime.datetime.now().astimezone().isoformat(timespec='minutes')+'。仅报告完成核验的整块。独立确认尚未启动。')
 para('已复算的记录量　'+str(receipt))
 para('上海两张 RTX 4090 分卡运行，单请求 TP1。BF16 权重和 KV，FP32 GDN，32 槽 ReplaySSM，验证和草稿延伸各用 32 路 Split-KV，深度 1 至 15，greedy，禁思考，遇 EOS 停止，最多 4096 个新 token。速度均为 tok/s。区间以题为整簇做 10,000 次配对重采样。')
 p0()
 para('表 2　三种参考轨迹上的同前缀对照',2)
 para('同一来源的起点逐分支恢复状态。主分析限三来源均到达的计划位置，每题内等权位置、等权来源、等权题，分别累积交付和时间再相除。同一位置在不同来源不一定具有相同文本。')
 matrix('P1')
 para('表 3　组件消融和实际动作',2)
 tab('档位 控制器 配对起点 有效起点 加权吞吐 原始吞吐 ms/轮 深度 接受 交付 无效 检查 回读 分段 峰值MiB','group m eligible available tps raw_tps ms k accepted n waste checks reads bursts max_mib',[r for r in rows('P1_matrix')if r['source']=='all'])
 para('表 4　相同草稿总数的分配收益',2)
 para('均分和打乱均为事后期望。用实测的逐起点固定深度交付与时间查表。在线与预知的差额包含判断、读回、分段和路径差异。每个方法都与自己的预算作比较。')
 tab('输入 方法 分配 草稿总数 轮数 每轮交付 ms/轮 吞吐','group m mode drafts points commit ms tps',[r for r in rows('P2_allocation')if r['scope']=='strict'])
 para('表 5　同动作计时与换卡',2)
 tab('输入 方法 变体 参照 题数 每轮差ms 下界 上界 每查差ms','group m a b keys per_round_ms per_round_ms_lo per_round_ms_hi per_check_ms',rows('P2_delta'))
 tab('输入 方法 起点 输出与深度相同 比较数 换卡速度 原卡速度 倍数','group m starts equal rows ra rb ratio',[r for r in rows('P2_swap')if r['m']in ('lean','v3','double','stats','svip-tuned')])
 para('表 6　未见分布的高熵先导',2)
 para('SPEED-Bench v1.1 每档抽 32 道 open_books，题目和独立来源均排重。无可靠官方答案字段，重复四元组占比是风险信号，不能代替评分。')
 tab('输入 方法 请求 吞吐 TTFT秒 整题秒 长度 触顶 重复率','group m samples tps first req_s length cap repeat4',rows('P3_natural'))
 table('输入 A对照 自然比值及95%区间 胜/题 题内项 权重项 同输出数',[cols(t,'group b')+[ci(t),t['wins']+'/'+t['n']]+cols(t,'within wt same')for t in rows('P3_pairs')])
 matrix('P3')
 para('表 7　状态、首处分叉与质量回归',2)
 for f,label in [('P1_state','恢复与拒绝'),('P1_div','两来源首分叉')]:
  v=rows(f)
  if v:
   if f=='P1_state':para(f'{label}共 {len(v)} 项复核，覆盖 {sum(int(t["flush"]) for t in v)} 项合并标记。')
   else:para(f'{label}共 {len(v)} 个来源轮。固定宽度重放全部一致，改变宽度后有 {sum(t["matches_other"]=="True" for t in v)} 个在该位置复现另一条轨迹的 token。其余原因仍未定位，不能一概归为浮点舍入。')
 if rows('same_start'):
  para('16 道题均核对了相同绝对位置。其中 13 道在原生轮起点有相同文本和相同的已消费候选前缀，但这 13 道的两条轨迹在干预前的完整 KV、递归状态和下一步草稿输入哈希都已不同。其余 3 道的原生轮边界不同。尚不能把首处分叉全部归给本轮验证宽度，也不能仅凭哈希差异判断数值偏差有多大。')
  tab('题号 同一轮起点 同一深度 已消费候选相同 完整KV相同 状态相同 A间隔 C间隔','key same_start same_k consumed_equal full_kv_same state_same margin_A margin_C',rows('same_start'))
 tab('方法 正确 题数 准确率 无效 触顶 与AR相同 对转错 错转对 差值 下界 上界','m correct n acc invalid limit same ar_to_wrong ar_to_right d lo hi',rows('P4_quality'))
 para('GPQA 是已曝光的短题，使用短档费用、关思考。不能据此推出长输入质量无损。')
 para('表 8　候选保留与独立确认设计',2)
 tab('输入 口径 对照 题数 σ 留出 可检变化% 非劣估算 2%估算 3%估算 5%估算','group mode b n sigma available mde_pct n_-1 n_2 n_3 n_5',[collections.defaultdict(str,r) for f in ['P3_power','P3_power_natural']for r in rows(f)])
 para('对题级汇总，影响量为两方法各自的 Nᵢ/均值 N − Tᵢ/均值 T 之差。样本量取向上取整的 (2.486475 × 标准差 / log(预期倍数))²。A 对 B/C 采用 0.99 单侧非劣界，A 对调优 SVIP 评估 2%、3%、5%。逐项功效 80% 不等于四项联合功效，四个下界均需过线且质量达标。留出分别 395、413 道，不自动使用。')
 para('当前 A 为预指定研究候选。旧 32K 自然吞吐已触发复核，必须保留原 V3。试点不能确证非劣、替换或质量无损。')
 for g in groups:
  r=[x for x in rows('P1_pairs_fork')if x['source']=='all'and x['group']==g]
  for x in r:
   if x['b'] in ('v3','double','svip-tuned','topgate','last','linear','stride','noadd','late','stats'):
    para(f"{names[g]}　{names[x['a']]} / {names[x['b']]}　{ci(x)}。"+('区间跨过或触及 1，方向尚未确定。'if float(x['lo'])<=1<=float(x['hi'])else '仅列为开发侧方向性证据。'))
 import judgement
 judgement.assess(rows,para,ci)
 para('逐卡运行预算',2)
 tab('任务 GPU 请求数 采样点 总秒数 请求内秒数 其余秒数 峰值MiB','job gpu requests starts elapsed request_seconds other_seconds peak_mib',rows('budget_wall'))
 para('总时长包括初始化、预热及退出等待，资格阶段按启动到第一次核验的时间估算。请求内时长包括该阶段的恢复和诊断，不能当作纯解码时长。初次资格检查缺少旧自检用图，失败耗时另估约 2 × 259 秒。首次汇总时双卡相同资格题误判为重复，修复汇总后复用已完成收据。')
 (Y/'REPORT.md').write_text('\n\n'.join(D)+'\n')
 (Y/'REPORT.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多轨迹先导实测</title><style>body{max-width:1180px;margin:auto;padding:2em;color:#173146;font:16px/1.7 system-ui}section{overflow:auto}h2{border-top:2px solid #28796e;padding-top:.7em;margin-top:2em}table{font:14px/1.5 system-ui;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;width:100%}td{padding:.45em .72em;text-align:right;border-bottom:1px solid #ddd}td:first-child{text-align:left}tr:first-child{background:#144864;color:white}tr:nth-child(even){background:#f1f6f8}</style><body>'+''.join(H)+'</body></html>')
if __name__=='__main__':generate()
