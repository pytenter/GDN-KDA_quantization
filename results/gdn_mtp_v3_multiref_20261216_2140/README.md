# Qwen3.5-9B 原生 MTP 多轨迹试点结果

[中文完整报告](REPORT.md) · [代码及复算命令](../../deployment_variants/20261216/gdn_mtp_v3_multiref_20261216_2140/README.md) · [方法映射](methods.json) · [运行参数](run_manifest.json) · [按卡吞吐](per_gpu_natural.csv)

**本轮试点已结束。** 26 个任务共核验 1,996 条请求收据，包含资格检查、诊断和多种策略的重复请求。旧试点的 960 条自然生成记录单独复算。下列分支行、统计派生行和请求数不能相加当成独立样本数。

## 高熵 SPEED-Bench 试点

每档 32 题。A 为单级逐枚判断的候选控制器，C 为原 Utility-v3。自然生成按首包后的总输出量除以总解码时间。同前缀实验在 A、C、SVIP-tuned 三种来源上分别恢复相同起点，先在每题内汇总共同位置和重复，再按题等权比较。区间按题配对重采样 10,000 次。

| 输入 | A 自然解码 tok/s | C 自然解码 tok/s | SVIP-tuned 自然解码 tok/s | A 对 SVIP-tuned 自然变化及 95% 区间 | A 对 SVIP-tuned 同前缀变化及 95% 区间 |
|---|---:|---:|---:|---:|---:|
| 8K | 126.282 | 117.267 | 117.864 | +7.143% [−2.510%, +16.877%] | +5.366% [+2.621%, +8.148%] |
| 32K | 102.186 | 101.577 | 102.141 | +0.044% [−10.179%, +12.478%] | +7.476% [+4.398%, +10.809%] |

两档同前缀结果支持进一步研究 A。自然解码的两个区间都跨过零，32K 的点估计尤其接近。旧试点中 A 的 32K 自然吞吐曾落后 C，仍需保留 C 作对照。GPQA 仅有 32 道题，每个方法有 8 至 10 条达到输出上限，不能据此认定质量无损。独立留出确认尚未运行。

## 数据索引

| 阶段 | 规模 | 数据 |
|---|---:|---|
| P0 旧试点自然生成 | 960 条 | [逐请求](P0_receipts.csv) · [吞吐分解](P0_pairs.csv) |
| P1 原题同前缀交叉回放 | 582 个有效起点 × 27 个方法 × 3 次 | [逐分支](P1_raw.csv.gz) · [覆盖](P1_coverage.csv) · [矩阵](P1_matrix.csv) · [配对](P1_pairs_fork.csv) · [首处分叉](P1_div.csv) |
| P2 等草稿预算分配 | 28,800 行派生记录 | [分配明细](P2_budget.csv.gz) · [汇总](P2_allocation.csv) · [动作成本](P2_time_raw.csv) · [独立 GPU 事件](P2_gpu_events.csv.gz) · [换卡回放](swap_raw.csv.gz) |
| P3 高熵自然生成 | 1,152 条，另有 64 条普通解码 | [逐请求](P3_receipts.csv) · [普通解码](P3_AR.csv) · [全部方法](all_natural_summary.csv) · [配对](P3_pairs.csv) |
| P3 高熵同前缀交叉回放 | 737 个有效起点 × 9 个方法 × 2 次 | [逐分支](P3_raw.csv.gz) · [矩阵](P3_matrix.csv) · [配对](P3_pairs_fork.csv) · [对角分解](P3_diagonal.csv) |
| P4 GPQA 检查 | 32 题 × 6 个方法 | [逐题](P4_cases.csv) · [分数及截断](P4_quality.csv) · [判分规则](scorer.json) |

[原始协议](PROTOCOL.md) · [设备和版本](environment.json) · [请求索引](receipt_index.csv) · [控制器校验](cpu_parity.json) · [插入分支前后对照](on_off.json) · [任务状态与早期故障](phase_status.json) · [复算计数](recheck.json)

公开数据保留配对键、时长、计数和哈希。压缩表使用标准 gzip。分叉表移除具体 token 和候选变化序列，GPQA 题单使用本轮编号。权重、预测器参数、题文、备选项、金标、生成文本、完整轨迹、设备 UUID 及原始日志留在受控归档中。P4 记录中的 speed8 是控制器路由标签，实际题面 token 数见 inputs。
