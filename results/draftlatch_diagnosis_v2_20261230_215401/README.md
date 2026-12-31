# DraftLatch Diagnosis V2 · 末枚等待与验证准备

[中文报告](REPORT.zh.md) · [完整分表](MEASUREMENTS.zh.md) · [CPU/GPU 时间线](timeline.html) · [代码审计](CODE.zh.md) · [复算记录](RECOMPUTE.txt) · [正式主实验 DL20556](../draftlatch_single104_20261229_2330/)

**本批定位末枚判断如何影响整轮耗时。** 在相同候选和交付轨迹下，仅追加计算的平均代价约为 9–11 μs。让主机等到末枚计算完成，代价升至约 633–636 μs。等待推迟了验证准备，减少了 CPU 与 GPU 并行工作的时间。历史环境没有同口径的事件时间线，尚无法把跨环境变化归给某一项硬件或软件差异。

本目录为 2026 年 12 月 30 日的开发题专项诊断。正式主表仍使用 [DL20556 的 20,556 条正式请求](../draftlatch_single104_20261229_2330/REPORT.zh.md)。两批数据分开统计。

## 诊断样本与结果

每模型 10 道开发题，共 12 个输入。MT-Bench 两轮按整场对话绑定。每个输入先记录一次事件，再计时三遍。每个任务用首包后的总交付量除以总解码时间，随后按 MT-Bench、GSM8K、HumanEval 各 1/4、SPEED 8K 和 32K 各 1/8 取加权几何平均。表中速度单位为 tok/s。

| 模型 | AR | single104 | SVIP | Step | 相对 SVIP | 相对 Step |
|---|---:|---:|---:|---:|---:|---:|
| 9B | 52.710 | 133.717 | 130.215 | 131.325 | +2.690% | +1.822% |
| 4B | 94.851 | 215.965 | 211.275 | 217.181 | +2.220% | −0.560% |

4B 相对 SVIP 在 10 题中赢了 5 题，逐次去掉一题后的增益范围为 −0.268% 到 +2.429%。[敏感性记录](stats/stability.csv) 保留逐遍结果与删一题范围。4B 的一次 Step 插桩记录出现 505.398 ms 间隔，保留在[异常记录](stats/probe_gaps_gt_1ms.csv)中。所有插桩遍都与吞吐计时分开。

### 四路开销对照

每档选一个输入。A 为 single104，B 额外计算末枚熵与判断但不读回，C 仅等待末枚完成事件，D 计算并读回标量。B、C、D 不改变选深。k=15 不额外触发。下表按实际触发次数归一，再按四基准等权，单位为 μs/次。

| 模型 | B−A 仅计算 | C−A 仅等待 | D−A 计算和读回 | D−C 相对仅等待 |
|---|---:|---:|---:|---:|
| 9B | 9.103 | 632.907 | 667.108 | 34.201 |
| 4B | 10.684 | 635.756 | 662.140 | 26.384 |

[逐档配对](stats/pair_cost.csv) · [加权结果](stats/weighted_cost.csv) · [准备与重叠](stats/meta_overlap.csv) · [静态时间线](timeline.svg)

独立 4B 探针在 45 轮中记录了 196 个草稿推进步骤。LM Head 均值为 1,286.557 μs，占该探针记录的步骤时间 81.161%。这个占比只适用于该输入和探针范围，不能直接换算成整模型加速。

## 数据与代码入口

| 内容 | 文件 |
|---|---|
| 测量协议、环境、验收与异常 | [环境说明](ENVIRONMENT.zh.md) · [面板](panel.csv) · [验收](ACCEPTANCE.json) · [阶段](raw/stages.csv) |
| 504 条请求，96 条 AR、408 条投机 | [逐请求](raw/requests.csv) · [流式包计数和时刻](raw/packets.csv.gz) · [逐输入](stats/by_input.csv) |
| 82,252 个有交付的投机轮 | [逐轮](raw/rounds.csv.gz) · [逐深度](stats/by_depth.csv) · [轨迹核验](tools/stats.py) |
| 378 条无探针计时与 126 条插桩记录 | [四基准等权](stats/new_macro.csv) · [CPU/GPU 事件](raw/time.jsonl.gz) · [可交互时间线](timeline.html)，下载 HTML 后在浏览器本地打开 |
| 另计两条独立探针 | [草稿图内分解](components/) · [LM Head 汇总](stats/component_mean.csv) · [AR 元数据](ar_probe/) |
| 实验代码与补丁 | [插桩源码](src/) · [9B 差异](raw/online3_9B.diff) · [4B 差异](raw/online3_4B.diff) · [预热记录筛选修正](fix/postcheck.diff) |
| 跨批次分析 | [历史复算](HISTORY.zh.md) · [历史证据](prior/) · [版本核对](revision_check.json) |

## 公开复算

在本目录使用 Python 3.11 标准库，无需 GPU、模型或网络。以下三个命令依次校验归档、复建统计与时间线、独立交叉核验关键结果。macOS 可用 `shasum -a 256 -c SHA256SUMS` 替代首条命令。

```bash
sha256sum --quiet -c SHA256SUMS
python3 -B tools/recompute.py
python3 -B tools/verify_release.py
```

[复算说明](REPRODUCE.zh.md) · [完整复算](tools/recompute.py) · [独立核验](tools/verify_release.py) · [公开清单](SHA256SUMS)

原始 ZIP 的 121 个清单条目全部有公开对应文件。100 个保持字节一致，21 个涉及脱敏、说明和相应校验或导出逻辑。原件摘要见 [ORIGINAL.sha256](ORIGINAL.sha256)，公开改动和两版摘要见 [PUBLICATION.json](PUBLICATION.json)。原件清单只用于追溯，公开目录用 SHA256SUMS 核验。逐请求、逐轮、分包、事件、独立探针及四路成本表均保留原始字节。

原始 ZIP、部署配置、私有运行记录、题面、模型输出和模型资产留在私有环境。公开数据可复核记录之间的一致性与统计量。逐 token 比对由私有引擎完成，公开复算核对其结果标志、长度和停止记录。
