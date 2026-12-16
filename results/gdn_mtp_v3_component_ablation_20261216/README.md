# Qwen3.5-9B 原生 MTP · Utility-v3 组件消融

[中文报告](REPORT.md) · [研究协议](PROTOCOL.md) · [实验代码与核验命令](../../deployment_variants/20261216/gdn_mtp_v3_component_ablation/README.md) · [运行清单](manifest.json) · [文件摘要](SHA256SUMS)

这轮在 CPU 上回放 128 道题的 2,852 个已提交前缀。成本来自原有 128,340 个 GPU 计时记录。每档使用 64 道题，8K 有 1,382 个前缀，32K 有 1,470 个前缀。每个方案的吞吐按总提交 token 数除以总回放秒数计算。

## 三个候选的回放结果

| 候选 | 8K tok/s | 32K tok/s | 相对冻结 V3 的变化，8K / 32K |
|---|---:|---:|---:|
| A 单预测器，用 Top-1 概率序列逐枚检查 | 143.148 | 142.000 | +0.748% / −0.010% |
| B 双预测器，间隔 1 或 2 枚 | 142.886 | 141.801 | +0.564% / −0.150% |
| C 冻结 Utility-v3 | 142.084 | 142.014 | 基准 |

下一步优先验证 A。它把每档参数量从 9,885 或 11,085 降到 1,785，32K 的回放吞吐与冻结版接近。候选选择使用了开发数据，仍需独立题集确认在线吞吐与质量。本轮新增 GPU 请求为 **0**。[既有 8,064 条在线请求](../gdn_mtp_utility_v3/final_20261216/README.md)单独列作历史参考。

## 数据索引

- [原实验复核](01_reproduction.csv) · [输入特征](02_features.csv) · [成本](03_cost.csv) · [组合消融](04_factorial.csv)
- [控制器](05_controllers.csv) · [继续决策](06_continuation.csv) · [深度](07_depth.csv) · [成本权重](08_price.csv)
- [归因](09_attribution.csv) · [跨档迁移](10_transfer.csv) · [候选汇总](11_candidates.csv) · [待执行的 GPU 确认计划](12_confirmation.csv)
- [按题统计](paired_prompts.csv) · [配对估计与区间](paired.csv) · [计时轮换](clock_rotations.csv) · [原始审计摘要](audit.json)
- [分表](tables/) · [图](figures/) · [HTML 报告](REPORT.html)

本目录的九个压缩 CSV 含前缀哈希、题目标识、折号、提议深度、接受数、提交量、成本与决策。四个 P3 文件用于组合消融，两个 P9 文件用于嵌套选择，三个 P10 文件对应上表的 [A](P10_A.csv.gz)、[B](P10_B.csv.gz)、[C](P10_C.csv.gz)。同一前缀在不同方案中重复出现，不能把它们当成独立样本。配对统计按题聚合。

在仓库根目录运行以下命令即可用 Python 标准库核对已发布的文件、复算 18 个回放吞吐值及 150 个配对比值。

```bash
python3 -B deployment_variants/20261216/gdn_mtp_v3_component_ablation/verify_release.py
```
