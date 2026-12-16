"""Rebuild both presentations from the paired CSV tables. No inference."""
from base import *
import html, re, base64
md=[];page=[];nav=[]
def text(s):
    md.append(s.strip()+'\n')
    for piece in s.strip().split('\n\n'):
        e=html.escape(piece).replace('\n',' ')
        e=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',e)
        e=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',e)
        page.append('<p>'+e+'</p>')
def h(s,level=2):
    tag='s'+str(len(page))
    if level==2:nav.append((s.split(' · ')[0],tag))
    page.append(f'<h{level} id="{tag}">{s}</h{level}>');md.append('#'*level+' '+s+'\n')
def f(v):
    if v is None or v=='':return '—'
    if isinstance(v,str):return v
    if isinstance(v,int):return str(v)
    return f'{0 if abs(v)<.0005 else v:.3f}'
def tab(head,records):
    labels=head.split()
    s=['| '+' | '.join(labels)+' |','|'+'|'.join(['---']+['---:']*(len(labels)-1))+'|']
    out=['<div class="wrap"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in labels)+'</tr></thead><tbody>']
    for r in records:
        assert len(r)==len(labels),(r,labels)
        v=[f(x) for x in r]
        s.append('| '+' | '.join(v)+' |')
        out.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in v)+'</tr>')
    page.append(''.join(out)+'</tbody></table></div>');md.append('\n'.join(s)+'\n')
def data(name,panel='V3',g=None):
    return [r for r in rows(O/(name+'.csv')) if (panel is None or r['panel']==panel) and (g is None or r['group']==g)]
def extract(r,fields):return [float(r[k]) if r[k] else None for k in fields.split()]
def pic(i,cap):
    path=f'figures/figure{i}'
    md.append(f'![Figure {i}]({path}.png)\n\nFigure {i}. {cap} [矢量 PDF]({path}.pdf)\n')
    encoded=base64.b64encode((O/(path+'.png')).read_bytes()).decode()
    page.append(f'<figure><img alt="Figure {i}" src="data:image/png;base64,{encoded}"><figcaption>Figure {i}. {cap} <a href="{path}.pdf">PDF</a></figcaption></figure>')
def joint(name,methods,cols,labels={},panel='V3'):
    index={(r['group'],r['method']):r for r in data(name,panel)}
    return [[labels.get(k,k),*[j for g in G for j in extract(index[g,k],cols)]] for k in methods]
def pairtable(panel='V3'):
    z=[]
    for r in data('paired',panel):
        if r['ref']=='B0' and r['method'] in B[1:]:
            z.append([qid(r['group']),r['method'],r['wins']+'/'+r['prompts'],r['ties'],*extract(r,'median_pct gain_pct lo hi p holm')])
    tab('输入 策略 胜题 平题 题增幅中位% 汇总变化% 下界% 上界% p Holm',z)
B=['B'+str(i) for i in range(8)]
bn=['B0 原始 V3','B1 强制间隔 1','B2 禁止提前锁定','B3 补齐时可中断','B4 到达后复查一次','B5 可反复延长','B6 中断与延长','B7 异常触发中断']
bl=dict(zip(B,bn))
an={'A0':'A0 原始 V3','A1':'A1 免判断费','A2':'A2 去掉首错后多猜','A3':'A3 修复过早停止','A4-8':'A4 只补 L≥8','A4-12':'A4 只补 L≥12','A4-15':'A4 只补 L≥15','A5':'A5 只修 L≤2','A6':'A6 已访问位置检错','A7':'A7 逐枚检错并计费','A8':'A8 理想首错即停','A9':'A9 完整 Oracle','A2+A3':'A2 与 A3 联合','A2+A4-8':'A2 与长链修复联合','A2+A3-free':'联合且免全部附加费'}
h('原生 MTP 何时该停止，何时值得继续',1)
text('Qwen3.5-9B  ·  Utility-v3  ·  SPEED-Bench v1.1  ·  2026 年 12 月 16 日')
text('**建议先预测继续生成的净收益，保留低成本首错检测作为第二个输出。** 主面板约 22% 的前缀过早停止，却贡献接近一半净效用损失。只要能准确挑出值得继续的前缀，收益空间很大。现有预测器在锁定后多看几次，仍常把无法多提交的轮次延长。')
text('**本轮没有达到双卡验证门槛。** B3 在 8K 有小幅收益，32K 缺乏稳定证据。B4、B5 找回了部分长链，计费后没有稳定提速。下表均为基于历史 GPU 时钟的同前缀离线回放。只恢复既有预测器和策略的训练折拟合，没有训练新草稿头、修改目标权重、采集隐藏向量或运行新推理。')
h('P0 · 数据、隔离与历史复现')
text('代码比对基准为 301d07f。主面板使用每档 64 题的原始开发记录。32 槽 FP32 ReplaySSM、完整草稿及完整目标历史，32 路分组 Split-KV，BF16 权重与 KV，单请求。每个前缀有 15 档真实时钟，各 3 次，按档取耗时均值。两张卡 8,064 条自由生成记录只核对历史版本，不放进本次分母。')
tab('面板 输入 有效题数 严格前缀 全部可回放 深度数 每档重复',[[p,qid(g),next(x['prompts'] for x in data('P0',p,g)),next(x['n'] for x in data('P0',p,g)),next(x['n'] for x in data('sensitivity',p,g) if x['scope']=='recoverable'),15,3 if p=='V3' else 1] for p in ['V3','V4'] for g in G])
text('V3 共恢复 130,140 次实测。另有 40 个分叉前缀，其中 22 个接受数不单调。V4 的 1,276 个有效标签中仅 727 个有完整宽度计时，另 549 个不推算吞吐。再找回 20 个有完整计时的边界或分叉前缀。V4 两档 27、23 道题全部在 V3 里出现，严格前缀哈希分别重合 9、12 个。V4 只用于辅助验证，不能当成新的独立测试集。')
text('m 是已观察的草稿数，k 是最终送验数。L 是连续接受长度，15 表示右删失。N 包含目标补发，正常轮为 min(k,L)+1。全量敏感性按实际宽度取 N，遇 EOS 截止，不赋予分叉轮共同 L。T 为历史整轮时钟，吞吐为总 N 除以总秒数。')
text('每个原始题号只在一折。按 V3 的 control 哈希分四折，外折训练侧使用原内折预测，留出侧使用原折外预测。固定此前冻结的 8K logit-F1 / D4、32K logit-F12 / D3 和步长集合 {1,2}。V4 按原题折号，用训练侧原脚本、种子 446 恢复同款逻辑回归头。预测复原检查最大绝对误差小于 0.000001。四折控制器按 refit3.py 重建。历史开发过程曾按汇总结果筛选方法，本轮没有重新选优，不能据此声称独立泛化。')
methods=['Fixed-5','Fixed-6','svip-opt','dloop-full','v2','V3','forced','noearly','static','V3-zero','First-error','Oracle']
tab('基线 V3面板8K V3面板32K V4面板8K V4面板32K',[[r[0],*r[1:],*t[1:]] for r,t in zip(joint('P0',methods,'tok_s'),joint('P0',methods,'tok_s',panel='V4'))])
text('单位 tok/s。最佳固定深度为 8K 的 5 和 32K 的 6，按全组列示作为事后基准。静态调度沿用冻结的 sched0 和 sched5，不在这批前缀重新选。V4 的 V2 为原折配方复算补充。全部固定深度见 [P0](P0.csv)。90 个有存档的汇总值均通过复算。V3 面板逐前缀核对四条路径、V4 核对 V3 和静态的深度及费用，共 12,862 项一致。')
text('**V2 复现差异。** 原始折外记录逐条取 k、间隔费用和实测时钟，复现 24 个分折结果。另在本机用相同预测缓存重拟合旧控制器，8K 的 MLP32×32 在折 0、1 有 57 条深度或计费差异，26 条深度变化，31 条深度相同但费用不同。8K 汇总 139.742 变为 139.795 tok/s，32K、SVIP 和 DLoop 一致。差异定位到重新拟合后的决策，尚不能将原因唯一归于平台浮点差异。原始 8K 主基线保留 139.742。详见 [重拟合对照](legacy_checks.csv) 和 [差异清单](V2-refit-differences.csv)。')
h('表 1 · Oracle 差距分解')
tab('策略 8K吞吐 变化% 追回% 32K吞吐 变化% 追回%',joint('table1',an,'tok_s gain_pct closed_pct',an))
text('追回比例为 (策略吞吐−V3)/(Oracle−V3)。A1 保留原动作与分段开销。A2–A5 只替换 k 对应的实际时钟与提交数，冻结 V3 已计的判断与分段费用，因此是理想边际干预。A2 保留首错成本，A3 不改多猜轮，A4 的三档集合互相包含。A5 在 L≤2 时取 max(1,L)。A6 在原决策点上检测并停止，支付至该点的实际路径费用。A7 在原深度上限前逐枚检测，首次出错就停，按每枚完整判断费估计。无机会再改变深度的最后一枚不额外收费。A8 取 min(15,L+1)，同时补短、截长且不计控制开销，不能当成单独检测首错的效果。')
text('A9 以原始时钟迭代求最大总提交量与总时间之比。主面板所有最优 k 都等于 max(1,L)。V4 的 32K 有两条例外，L=0 时 k=15 与 k=1 都交 1 枚，分别耗时 69.200 与 113.319 ms。L=2 时 k=3 与 k=2 都交 3 枚，分别为 30.434 与 32.316 ms。V4 每档仅一次计时，保留时钟异常，不能据此建议加深草稿。[两条例外](oracle_mismatch.csv)')
text('单独修复过早停止比仅修首错后多猜的点估计高 0.853% 和 0.563%，对应配对区间为 [−1.450%, 3.191%]、[−1.564%, 2.898%]，两种需求都值得重视。两项同时修复可追回 74.612% 和 72.123%。不同干预的吞吐收益不能相加。')
pic(1,'Share of the V3-to-oracle throughput gap recovered under separate counterfactual interventions. The two joint interventions alter both early stops and excess drafts.')
h('表 2 · 按真实接受长度分层')
def strat(name,cols,fields):
    tab(cols,[[qid(r['group']),r['bin'],r['n'],*extract(r,fields)] for r in data(name)])
strat('table2','输入 L 前缀 占比% k 平均L N 短% 长% 无效 首错后 错失 效用损失 损失占比%','pct k L N early_pct over_pct waste after_error miss utility_loss loss_share_pct')
text('无效数为 max(k−L,0)，首错后额外无效数为 max(k−L−1,0)，错失数为 max(L−k,0)。每个前缀按 U=N−ρT 计算效用，ρ 为该档训练折最快固定深度的汇总吞吐。损失为 Oracle 与 V3 的效用差，单位是等价提交 token。另用训练折 ρ 直接选逐行事后最优，两个面板上都得到相同深度。')
tab('可加总的净效用损失 8K占比% 32K占比%',[[label,*[next(float(x['pct']) for x in data('utility_partition','V3',g) if x['term']==k) for g in G]] for k,label in [('miss','过早停止'),('post_first','首错后的多猜'),('first','第一枚错猜的可避免部分'),('fee','判断费用'),('segments','分段开销')]])
text('这里把执行费单列，再以原始时钟依次比较实际深度、截到首次错误的深度和最优深度。L=0 至少仍须猜 1 枚。按错误类型分组时若包含执行费，过早停止轮合计占损失 49.744% 和 49.280%，多猜轮为 49.790% 和 49.848%。因此多猜总损失与过早停止接近。L≥8 仅占 22.938% 和 27.619% 的轮次，却占损失 43.776% 和 45.661%，占错失草稿 799/1,081 和 880/1,159。')
pic(2,'Joint counts of chosen depth and the longest accepted draft prefix. Above the diagonal V3 overproposes. Below it, accepted drafts remain available.')
pic(4,'Utility loss by realized acceptance length and direction of the decision error. Loss is priced at the training-fold throughput.')
h('表 3 · 锁定发生在何时')
strat('table3','输入 首锁m 前缀 k 补齐 已错% 补齐首错% 多猜% 过短% 无效 错失 损失 省µs','k fill already_wrong_pct first_in_fill_pct over_pct early_pct waste miss utility_loss saved_us')
text('8K、32K 首次锁定位置中位数为第 3、5 枚，平均还需补齐 1.724、0.897 枚。若仅统计提前锁定的 912、497 轮，平均补齐 2.612、2.654 枚，其中 226、95 轮到达锁定点时仍能多接收。没有隐式触顶样本。表中省时是在 k 不变时少做的逐枚判断，最多计到 m=14。')
tab('首错所在阶段 8K轮数 占多猜% 占损失% 32K轮数 占多猜% 占损失%',[[label,*[z for g in G for r in data('events','V3',g) if r['kind']==k for z in [r['n'],*extract(r,'of_over_pct share')]]] for k,label in [('observed','原判断点'),('skipped','CONTINUE 跳过'),('fill','LOCK 后补齐')]])
text('三类按第一枚错误的位置互斥划分。已观察该位置仅指控制器作过决策，不代表它知道真实正误。8K、32K 原策略相对逐枚无提前锁定实际少付 275.461、194.862 µs/轮判断费，仍未获得吞吐优势。只修补齐期间首错后的浪费，理想收益为 1.294%、0.430%。32K 另有 4.947% 的理想收益来自修复当场停止且过短的轮次，单纯延长早已锁定的草稿无法覆盖这些轮次。')
pic(3,'First lock positions against realized acceptance length. Rows above the diagonal already contain a rejection when the controller locks.')

h('表 4 · 修改锁定深度的收益')
tab('策略 8K吞吐 对V3% 对强制% 对无早锁% 32K吞吐 对V3% 对强制% 对无早锁%',joint('table4',B,'tok_s vs_v3 vs_forced vs_noearly',bl))
text('B1 仍允许提前锁定，只把 CONTINUE 限为 1。B2 每枚重新决定，m=14 时选 14 或 15。B3 仅在补齐途中复查，当前最佳深度等于 m 就中断。B4 在到达原锁定点且获得新信息后复查一次。B5 每到新终点重复复查。B6 先处理途中中断，一旦停止就不延长，未中断才在终点延长。B7 只在补齐途中发生异常时执行 B3 判断。')
text('B7 按每个外折训练题、每个 m 分别冻结六种信号的尾部 5% 分位点。低 Top-1、低概率差、高熵、低累计对数概率、大幅环比下降、相对前几枚均值大幅下降中任一触发。阈值只由训练特征计算。测试时仅查看已生成的草稿。')
tab('输入 方法 k N 判断 中断% 延长% 平均延长 错延轮 错延总ms 保8% 保12% 保15%',[[qid(r['group']),r['method'],*extract(r,'k N checks interrupt_pct extend_pct added'),r['wrong_n'],*extract(r,'wrong_total_ms keep8 keep12 keep15')] for r in data('table4')])
text('保 d 表示 P(k≥d | L≥d)。错延指延长后未增加提交，额外时间按同前缀与 V3 的完整差额计算。B4 降低了平均错失，8K 从 0.782 到 0.623，32K 从 0.788 到 0.745。但 280 和 130 次延长中有 146 和 78 次未增加提交。B5 找回更多长链，却在两档都变慢。B3 截短 215 和 46 轮，分别有 173 和 38 轮提交不变，另有 42 和 8 轮少交，合计少交 55 和 8 枚，节省 664.951 和 90.841 ms。')
pic(5,'Throughput versus the mean number of predictor calls. Each point uses the same prefixes and includes measured decision and segmentation costs.')
pic(7,'Long-chain retention versus excess proposals. Extending at lock endpoints raises retention at the expense of more rejected drafts.')
h('统计 · 按题配对与稳健性')
text('主比较预先指定为两档各 B1–B7 对 B0，共 14 项。按原题整簇重采样 10,000 次，每次用总量重算相对吞吐，给出百分位 95% 区间。p 为按题成对交换 10,000 次的双侧检验，统计量为绝对对数吞吐比，采用加一修正。Holm 只校正主比较，区间未同时校正。胜题按同题全部前缀汇总，平题单列。')
pairtable()
text('B3 与 B7 在 8K 的小收益通过本轮 14 项 Holm 校正，但只有 B3 的多数题取得改善。32K 两项均未显示稳定收益。B3 相对 B2 的 8K、32K 吞吐变化为 −0.118% 和 +0.029%，区间都跨零。B7 的 8K 胜题仅 28/64，题增幅中位数为 −0.020%。')
text('加回分叉轮，V3 两档为 1,400 和 1,492 条。B3 相对 V3 提升 0.552% 和 0.057%。单独使用三次原始计时，B3 增幅范围分别为 0.545%–0.553%、0.055%–0.060%。这些计时共享相同前缀。原始分叉无法识别单一 L，因此不进入表 1 的依赖 L 的干预、分层表或长链保留率。见 [全量敏感性](sensitivity.csv) 与 [分次计时](repeats.csv)。')
h('表 5 · 成本与部署条件')
tab('输入 策略 零判断费 当前吞吐 增幅% 新增判断 对V3每轮 对V3每次 对强制每次 对无早锁每次 上GPU',[[qid(r['group']),r['method'],*extract(r,'zero current gain_pct extra B0_us_round B0_us_check B1_us_check B2_us_check'),'否'] for r in data('table5')])
text('时间余量单位为 µs。先算在提交量不变时能与对照打平的总余量，即本策略总 N 除以对照吞吐，再减去本策略总秒数。按轮除以前缀数，按次除以本策略全部判断数。负数表示尚需节省，不能作为可花费的开销。若只在新增判断时付费，B3 对 V3 每新增一次判断的预算分别为 199.324 和 42.498 µs。详细口径见 [部署余量](headroom.csv) 和 [成本表](table5.csv)。')
text('原始 T(k) 包含草稿、验证、提交、草稿延伸和原图切换。仅在其上加观察分段增量及控制器费用。每次从 a 到 b 的分段增量采用原始实测中位数之差 t(1,a)+t(a,b)−t(1,b)，允许为负，逐段望远镜相消。判断费用采用历史 cost1 中 utility 路径的隔离主机中位数，单步分别为 89.761 和 91.584 µs，已含观察、决策与标量回读。它是旧回放费用代理，新策略未进行 GPU 实测。')
text('独立记录的单步特征 GPU 时间约 50.560、50.368 µs，预测约 53.248、53.248 µs，回读等待约 50.815、51.182 µs。三项存在时间重叠且计时范围不同，不能相加。另查 161 个诊断轮，验证宽度不变与切换的选择操作同为约 77–79 µs，不另加到 T(k)。详见 [诊断](probes.csv) 和 [按折费用](costs.csv)。')
text('B7 未触发时按一次单步特征 GPU 时间估算，触发时只收一次完整费用。监控读回没有独立新测，按零至整次判断费两个情形，8K 增幅从 0.455% 到 0.219%，32K 从 0.085% 到 −0.037%。成本扫描使用 0、10、25、50、75、100、150、200、300、500、1000 µs 替换判断价，动作不变，保留分段与未触发监控成本。')
pic(6,'Sensitivity to the per-decision cost at frozen actions. Curves include measured full-round times, segment corrections and the estimated monitor cost.')
h('辅助 · V4 的 727 个完整计时前缀')
tab('策略 8K吞吐 增幅% 追回% 32K吞吐 增幅% 追回%',joint('table1',['A0','A1','A2','A3','A4-8','A6','A7','A8','A9'],'tok_s gain_pct closed_pct',an,'V4'))
pairtable('V4')
text('V4 只复用了已采的不同轨迹，执行 V3 的同一组策略。B3 在 8K 为 +1.031%，32K 为 −0.013%。B5 在 8K 下降 2.170%，32K 上升 0.308%。加入 20 个额外可恢复样本后 B3 为 +1.029% 和 −0.015%。每档仅 27 和 23 道题，重叠与单次计时使其不适合单独用于决定上线。')
h('决策 · 下一轮值得做什么')
text('**1–4 主要损失。** 过早停止是最大的单项，全部多猜相加与它接近。只消除首错后的额外多猜追回 34.851% / 34.381%，在已有判断位置完美检错追回 22.734% / 27.520%，逐枚检测并计费追回 32.708% / 33.145%。只修过早停止追回 39.185% / 37.550%，其中仅补 L≥8 已能追回 29.252% / 28.668%。两类修复的直接差异不能明确区分。')
text('**5–8 锁定与间隔。** 保留提前锁定作为成本可控的对照，把额外判断集中在有机会改变决策的位置。原始自适应间隔相对同预测器强制间隔 1 约为 +0.693% / +0.050%，尚不足以单独支撑主要提速主张。8K 可以小幅受益于中断，32K 的复查收益有限。复查终点能找回长草稿，却常为无效延长付费。')
text('**9 下一代预测目标。** 优先预测在当前已见信息下再走 1、2 或 4 步的净提交收益，同时输出当前链已错的风险。把“后面还有几枚能接收”和“错后继续的代价”分别校准。先在冻结折外轨迹上考察高接受长链和错误延长，不把 Oracle 的未来标签作为线上输入。')
text('**10 隐藏状态。** 当前不建议投入双卡。以 B3 当前提交收益为准，若每次判断都调用新模块，8K、32K 超过 V3 的总增量预算只有 52.288、5.308 µs/次。若要求超过 B2，预算为 −11.214、2.657 µs/次。新特征若改变决策，这些预算要重算。现有信号尚未跨两档稳定达到 3%。')
text('**11 后续最小试验建议。** 先用现有特征在训练折内筛选净收益预测，预留新题确认。若未来两档扣费后稳定超过 3%，再申请单卡 4090。建议 8K、32K 各 16 道未用于本轮的提示，对比 V3、无提前锁定和一个冻结候选，每题三次轮换，共 288 条自然生成请求。只为测成本时先用每档 4 题做独立诊断。该规模只作工程筛查，不能保证统计功效。本轮未启动这批请求。')
h('复算 · 数据与代码索引')
text('仓库内独立路径为 deployment_variants/20261216/gdn_mtp_oracle_lock、run/gdn_mtp_oracle_lock_20261216 和 results/gdn_mtp_oracle_lock_20261216。完整运行方式与冻结代码来源见随包 README。表格保留三位小数，CSV 保留复算精度。')
for i,name in enumerate(['差距分解','接受长度','首次锁定','策略消融','成本敏感性'],1):
    text(f'[表 {i}　{name}](table{i}.csv)')
text('[配对检验](paired.csv) · [执行开销扫描](cost_curve.csv) · [效用分解](utility_partition.csv) · [决策事件](events.csv) · [机制变化](mechanism.csv) · [额外比较](contrasts.csv) · [数据重叠](overlap.csv)')
(O/'REPORT.md').write_text('\n'.join(md))
css="""body{margin:0;background:#f4f7fa;color:#19344b;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}article{max-width:1150px;margin:0 auto;background:white;padding:36px 5vw 90px}h1{font-size:clamp(25px,3vw,41px);letter-spacing:-.04em;line-height:1.3}h1+p,figcaption{color:#506880;font-size:14px}h2{font-size:23px;margin-top:2em;padding-top:18px;border-top:2px solid #1a4763;scroll-margin-top:65px}p{max-width:63em}strong,a{color:#076960}a{text-underline-offset:.2em}nav{position:sticky;top:0;z-index:5;background:#102f46;overflow:auto;white-space:nowrap;padding:11px 4vw;text-align:center}nav a{font-size:14px;color:#fff;text-decoration:none;padding:8px 14px}nav a:hover{background:#0b746d}.wrap{overflow:auto;margin:16px 0 25px}table{border-spacing:0;min-width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:6px 10px;text-align:right;border-bottom:1px solid #deebf3}th{background:#e4eff5}td:first-child,th:first-child{text-align:left;font-weight:600}tr:hover{background:#f1f7f5}figure{margin:24px 0 36px;break-inside:avoid}img{display:block;width:100%}figcaption{font-style:italic} @media print{nav{display:none}article{padding:0}table{font-size:10px}td,th{padding:3px}h2{break-after:avoid}}"""
(O/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Utility-v3 | 同前缀实验证据</title><style>'+css+'</style><nav>'+''.join(f'<a href="#{b}">{a}</a>' for a,b in nav)+'</nav><article>'+''.join(page)+'</article></html>')
print('generated',len(md),'sections')
