"""Render the ablation report using verified local artifacts. All files are read-only except the report."""
from pathlib import Path
import sys,csv,json
r=Path(sys.argv[1])
def rows(f):
    with (r/(f+'.csv')).open() as h:return list(csv.DictReader(h))
def js(name):return json.loads((r/(name+'.json')).read_text())
def f(x):return f'{float(x):.3f}'
def table(head,records):
    def join(row):return '| '+' | '.join(map(str,row))+' |'
    return '\n'.join([join(head),join(['---']*len(head)),*map(join,records)])
tags={'old_R4':'原 R4','R4_b06_lr1e-05':'重排 R4','R8_b08_lr2e-05':'R8'}
rank=rows('ranking')
quality=rows('quality')
grid=rows('grid')
train=js('training_all')
best=js('decision')['recommendation']
assert best['tag']=='R8_b08_lr2e-05'
assert len(train)==34 and len(rows('requests'))==1440 and len(rows('short_chain'))==279
gridt=table(['R','β=0.4','β=0.6','β=0.8','β=1.0','β=0.6 训练秒'],[
    [k]+[f(next(x for x in grid if int(x['k'])==k and float(x['beta'])==beta)['L5']) for beta in (.4,.6,.8,1)]+[f(next(x for x in grid if int(x['k'])==k and float(x['beta'])==.6)['train_s'])] for k in (2,3,4,5,6,8)])
seeds=table(['方案','446','447','448','L5 均值','样本标准差','L8 均值','L15 均值'],[
    [x['tag']]+[f(next(t for t in train if x['tag']==t['tag'] and t['seed']==s)['L5']) for s in (446,447,448)]+[f(x[c]) for c in ['L5','sd_L5','L8','L15']] for x in rows('three_seeds')])
qualityt=table(['输入','草稿头','起点','L5','L8','L15']+[f'≥{i} 枚 %' for i in range(1,6)],[
    [x['band'],tags[x['tag']],x['n']]+[f(x[n]) for n in ('L5','L8','L15')]+[f(float(x['P'+str(i)])*100) for i in range(1,6)] for x in quality])
fixed=rows('fixed')
ft=table(['输入','草稿头']+[f'k={i}' for i in range(1,6)],[
    [band,tags[tag]]+[f(next(v['decode_tps'] for v in fixed if v['tag']==tag and v['band']==band and int(v['k'])==k)) for k in range(1,6)] for band in ('8K','32K') for tag in tags])
cross=rows('crossfit')
assert all(x['k_by_heldout_fold']=='3 3 3 3' for x in cross)
ct=table(['输入','头','四折所选 k','解码 tok/s','含预填充 tok/s','解码变化 %','含预填充变化 %'],[
    [x['band'],tags[x['tag']],x['k_by_heldout_fold'],f(x['decode_tps']),f(x['e2e_tps'])]+[f(100*(float(x[c])/float(next(y[c] for y in cross if y['band']==x['band'] and y['tag']=='old_R4'))-1)) for c in ['decode_tps','e2e_tps']] for x in cross])
rt=table(['候选','综合解码变化 %','97.5% 下界 %','上界 %','综合端到端变化 %'],[[tags[x['tag']]]+[f(x[c]) for c in ['joint_pct','lo97_5_pct','hi97_5_pct','e2e_joint_pct']] for x in rank if x['tag']!='old_R4'])
stats=[]
for band in ['8K','32K']:
    for tag,k in [('old_R4',3),('R8_b08_lr2e-05',3),('R8_b08_lr2e-05',4),('R8_b08_lr2e-05',5)]:
        v=[x for x in rows('requests') if x['band']==band and x['tag']==tag and int(x['k'])==k]
        assert len(v)==48
        t=lambda col:sum(int(y[col]) for y in v)
        stats.append([band,tags[tag],k,f(t('decode_n')/t('rounds')),f(t('decode_ns')/t('rounds')/1e6),f(t('decode_n')*1e9/t('decode_ns'))])
statst=table(['输入','头','k','实际提交/轮','解码 ms/轮','解码 tok/s'],stats)
report=f"""# Ling-3.0-tiny 单层 MTP 递归训练消融

## 结论

同取 β=0.6、学习率 1e-5、训练 seed 446 时，重排 R4 的开发集 L5 为 1.832。R5 降至 1.812，R6 升至 1.852。R6 补齐三个种子后均值为 1.831，略低于重排 R4 的 1.833。该结果不足以支持只增加展开深度就能提升草稿质量。

**预定指标得分最高、通过保守替换标准的方案均为 R8、β=0.8、峰值学习率 2e-5。** 相对本卡重新测量的原 R4，四折选深的综合解码吞吐提升 1.875%，含预填充提升 1.546%。两档每折均选每轮提议三枚。训练展开 8 步与单轮推理提议 3 枚可以同时成立，服务保留逐枚早停。推荐使用 256 次更新的末次导出，训练 seed 446，SHA-256 为 `{best['sha']}`。

本结论适用于这张 RTX 4090、这三份导出和已曝光的开发题。未验证独立测试集、跨设备收益或更多训练种子。R8 同时改变了展开深度、学习率和损失权重，不能把吞吐变化只归因于深度。

## 训练筛选

原 R4 采用原始四步窗口。重排 R4 和所有新候选按各自展开长度重新分组标签，文档、标签位置与出现次数相同，链起点和实际位置权重可以不同。512 篇训练文档，64 篇开发文档。每次 256 次 AdamW 更新，每次累积两篇，32,504 次标签对应 28,569 个不同位置。训练范围为第 24 层可训练参数，冻结共享权重和路由校正偏置。L5 为首拒前连续接受数截到 5，开发集先按文档平均。以下为 seed 446 下学习率 1e-5 的 24 组结果。

{gridt}

追加两组学习率对照时，R6、β=0.6 在 5e-6、1e-5、2e-5 取得 1.773、1.852、1.797。R8、β=0.8 对应 1.754、1.840、1.883。R8 还在 seed 448 输给重排 R4。

{seeds}

34 次训练合计 {f(sum(x['train_s'] for x in train))} 秒，另计开发评估 {f(sum(x['eval_s'] for x in train))} 秒，训练峰值 {f(max(x['peak_GiB'] for x in train))} GiB。R8 入围配方 seed 446 训练 {f(next(x['train_s'] for x in train if x['tag']==best['tag'] and x['seed']==446))} 秒。各步损失权重、每步标签数、实际展开量及开发摘要见 [训练统计](training_all.json) 与 [各次进度](progress.csv)。[网格](grid.csv) · [28 种配方](all446.csv) · [种子复核](three_seeds.csv) · [入围模型](to_native.json)

## 真实引擎接受质量

31 题提供 246 个有效起点。每头独立生成 15 枚并封存后核验。原 R4 复现首轮 246 个起点的候选摘要与接受长度。三头合计 738 条，279 次短链检查的候选前缀和接受长度均一致。最后五列为无条件连续接受概率。

{qualityt}

R8 对第 4、5 枚的改善最明显。32K 第 5 枚从 13.445% 上升到 26.891%，首枚从 90.756% 变为 89.916%。[逐位置 1～15](quality.csv) · [逐起点](native_scores.csv) · [早停](short_chain.csv)

## 自然生成与推理深度

GPU 1 独立 TP1，batch 1。项目版 SGLang 0.5.19，完整 BF16 KV，FP32 KDA ReplaySSM 32 槽，目标验证和草稿延伸均用 16 路 Split-KV。非思考贪心，推理 seed 1，EOS 或 4096 枚。32 道题 × 三头 × 5 个深度 × 3 遍，合计 1,440 条，含 17 枚的短题。全部核对原 A1 的输入输出哈希、长度与终止原因。每个单元按三遍总提交量除以总耗时。纯解码排除首包。下表为固定深度的实际解码 tok/s。

{ft}

R8 在 k=2 略慢于原 R4，k=3 开始反超。继续增加提议数可以增加每轮提交，但耗时增加得更快。

{statst}

按长度和头独立四折选 k。每次用其余三折选择解码吞吐最高的深度，在保留折累计时间。含预填充沿用同一选择。

{ct}

8K 与 32K 吞吐比分别计算后取等权几何平均。按长度、熵和折分层抽样 10,000 次，每次以题为单位重新选 k。每项对原 R4 的比较使用 97.5% 双侧区间，Bonferroni 校正后名义整体覆盖率为 95%。两次对照均以原 R4 为参照。区间反映这张卡和固定导出的题间波动，未检验两个候选彼此的显著性。

{rt}

## 首轮 GPU 0 结果与自适应回放

首轮 GPU 0 的 960 条自然生成测速，分别按三次总吞吐的中位数汇总。原生头最优为 k=2，8K 和 32K 分别为 223.441 和 195.022 tok/s。原 R4 最优为 k=3，分别为 241.709 和 215.128 tok/s。两张卡的绝对速度和统计口径分开报告。

原生头及原 R4 各 246 个起点的离线回放中，冻结的 C5-11 在全部 492 个起点选择 k=2。原 R4 相对同头最佳固定深度的回放吞吐变化为 −1.384% 和 −3.930%。允许事后选 k=1～15 的理想上限分别为 +18.851% 和 +19.025%。这是已知实际接受结果和计时的事后选择，未测 R8 上的在线自适应。

[首轮报告](../kda_fastmtp_20261220_1633/REPORT.md) · [离线对照](../kda_fastmtp_20261220_1633/offline_summary.csv)

## 审计与复算

45 个正式批次，全部成功。另做 30 次独立诊断，未计入正式吞吐。保留完整题集，无输出不一致。公开版用设备别名区分计时来源。未对封存题做测试。[运行清单](manifest.json) · [批次环境](native_audit.csv) · [核验](verification.json) · [逐题](requests.csv) · [三遍计时](natural.csv) · [固定 k](fixed.csv) · [四折](crossfit.csv) · [排名](ranking.csv) · [决定](decision.json) · [校验和](CHECKSUMS.sha256)

从项目根目录执行。GPU 复跑步骤见[部署说明](../../deployment_variants/20261220/kda_fastmtp_ablation_20261220_1848/README.md)。

```bash
set -e
r=results/kda_fastmtp_ablation_20261220_1848
s=deployment_variants/20261220/kda_fastmtp_ablation_20261220_1848
(cd "$r" && shasum -a 256 -c CHECKSUMS.sha256)
python3 "$s/recompute.py" "$r" --reference results/kda_mtp_p26_p27_20261219_1012/natural.csv
python3 "$s/check_final_pair.py" results/kda_fastmtp_20261220_1633 "$r" --reference results/kda_mtp_p26_p27_20261219_1012/natural.csv
```
"""
(r/'REPORT.md').write_text(report,encoding='utf8')
