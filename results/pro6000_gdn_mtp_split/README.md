# GDN 同前缀 MTP 回放

在同一张 RTX PRO 6000 Blackwell Server Edition 上，对 32 条 32K 提示的 2,496 个已提交前缀运行完整草稿、目标引导 2K 原生选位和目标引导 2K 共同选位。每套包含四种隐藏向量与历史 KV 组合，分别由 FP32 和 LeapQuant 目标验证。合计 59,904 条评分记录，三个矩阵均无缺项。

| 草稿策略 | FP32 同源每轮提交 | LeapQuant 同源每轮提交 | 差值 | 提示级 95% 区间 |
|---|---:|---:|---:|---:|
| 完整草稿 | 3.369 | 3.284 | −0.085 | [−0.154, −0.013] |
| 目标引导 2K，各用原生选位 | 3.188 | 3.097 | −0.090 | [−0.155, −0.025] |
| 目标引导 2K，共用 FP32 选位 | 3.188 | 3.101 | −0.086 | [−0.151, −0.021] |

对 LeapQuant 目标，保留它自己的当步隐藏向量，改用 FP32 草稿 KV，完整草稿每轮多提交 0.030 个 token，目标引导 2K 多提交 0.032 个。2K 固定共同选位后仍多提交 0.028 个。这个效果涵盖历史形成过程和 KV 内容。首枚命中率在完整草稿提高 0.761 个百分点，在 2K 提高 0.240 个百分点，后者的区间跨零。

固定原生 LeapQuant 历史，只换 FP32 隐藏向量，完整草稿和 2K 分别多提交 0.001、0.008 个 token，两个区间均跨零。固定 FP32 历史时，切换到 LeapQuant 隐藏向量对 FP32 目标和 LeapQuant 目标的首枚命中影响方向相反。逐条件差值、接受深度和变动前缀数见 [完整中文表](tables-recomputed.md)。

原生 2K 选位在 2,119 个前缀上不同。只替换选位，保留 LeapQuant 自身的隐藏向量与历史 KV，首枚净命中数变化为 0，每轮提交变化 +0.004，95% 区间 [−0.010, +0.018]。该范围支持先排查目标验证路径，再尝试改善历史 KV 与目标的匹配。

## 核验

- 完整草稿归档四格逐前缀复现。首枚拒绝 FP32 为 206/2,496，LeapQuant 为 271/2,496。两种策略的原生捕获与交叉运行目标预测、根位置、隐藏向量和候选串逐条一致。
- 每次干预开始于 MTP 写入当步 KV 前。影子候选使用分支内当步信息和原有 KV，实际写槽经核对并逐字节回滚。共同选位组所有分支的有序位置哈希一致，首轮的 32 个非图索引读取也记录了实际物理页映射。 [完整草稿隔离核验](B-isolation.json) · [2K 隔离核验](F-isolation.json)
- 59,904 条评分中，52,505 条来自实际四位置验证或同一候选链的已有验证，7,399 条复用了匹配候选前缀的真实预测。68 条因果评分分层抽样在实机四位置验证中全部复现。每轮可提交量按连续接受草稿数加一个目标 token 计算。强制回放的实际推进每轮固定一个归档 token，并沿用忽略 EOS 的诊断设置。
- 普通解码和投机验证之间观察到决策差异。完整草稿的 FP32 和 LeapQuant 分别有 27/6,908 和 409/6,554 个候选决定不同。2K 分别为 30/7,039 和 425/6,998。逐位置核对限于与普通回放走到同一真实前缀的候选。两个路径的目标注意力和每轮宽度不同。普通和跨 W16 区间均观测到差异，不能据此将差异归给 W16 回滚或纯量化。干预表使用同一验证路径内的评分。 [完整草稿核对](B-ordinary-audit.json) · [2K 核对](F-ordinary-audit.json)
- 完整草稿使用同一批 2,496 个前缀、同一候选串和四位置验证，将目标注意力切回普通解码也使用的 FA2。FA2 与分组 split-KV 在 2,489/2,496 轮的接受长度一致。与普通解码相比，两个验证版本分别有 239/2,496 个首位 top-1 不同。更换注意力后端没有缩小这个差距，接下来应以相同输入和相同初始状态对照普通单步与验证候选零的投影、卷积、GDN 更新和 W16 计数。 [FA2 逐前缀核对](B-lq-backend-audit.json) · [实际内核与 Graph 收据](B-lq-fa2/manifest.json)

## 复算与原始记录

使用[逐前缀接受计数](acceptance-counts.jsonl.gz)可在 CPU 上复算四格、配对效应和提示级置信区间。

```bash
python3 -B results/pro6000_gdn_mtp_split/recompute.py
```

下列命令用于保存了完整候选序列和原归档凭据的服务器。

```bash
run=results/pro6000_gdn_mtp_split
python3 -B deployment_variants/20261207/pro6000_gdn_mtp_split/aggregate.py \
  "$run"/{B,F}-{fp,lq}-scored.jsonl \
  --old-baseline results/pro6000_gdn_acceptance --expected-prefixes 2496 \
  --expect B/native --expect F/native --expect F/common --strict \
  --out "$run/summary-recomputed.json" --markdown "$run/tables-recomputed.md"
```

[服务器复跑命令](../../deployment_variants/20261207/pro6000_gdn_mtp_split/README.md) · [可复算汇总](summary-recomputed.json) · [GPU 规格](../pro6000_vllm_lq_4k8k/hardware.csv)

公开计数保留前缀哈希、连续接受长度及验证来源。完整草稿序列、真实隐藏向量与中间日志保存在 PRO 6000 的原运行目录。
