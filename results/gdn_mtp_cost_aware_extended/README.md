# Qwen3.5-9B 自适应 MTP · 2026-12-14

**历史快照** · [12 月 15 日完整结果](final_20261215/README.md)已补齐原版 5,376 条和新题集 9,408 条。以下内容保留 12 月 14 日的检查时点。

截至北京时间 11:01:33，原版控制器的正式在线实验已核验 **4,544 / 5,376** 条请求。深度扫描和交叉回放均已完成。扩展控制器 V2 只收录代码、校准与预留题单，正式在线结果仍待核验。

[运行代码与复跑说明](../../deployment_variants/20261213/gdn_mtp_cost_aware_extended/README.md) · [运行配置和检查记录](manifest.json) · [复算脚本](verify.py) · [SHA-256 清单](SHA256SUMS) · [上一版数据](../gdn_mtp_early_decision/REPORT.md)

## 已核验的线上生成

两档输入各有 32 道主面板题和 32 道独立确认题。原版 `utility` 根据已观察到的草稿信号和继续计算的成本决定下一次检查时机或最终深度。`interval` 按开发集确定的固定间隔检查。下表报告自然生成的解码吞吐，单位为 tok/s。比值按同题同重复轮配对，用各方法在交集上的总解码 token 除以总解码秒数后再相除。区间为按提示重采样的 95% 置信区间。

| 输入 | 面板 | 固定 k=5 | 固定间隔 | 成本感知 V1 | V1 / 固定间隔 | 95% 区间 | 配对数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K | 主面板 | 123.516 | 118.360 | 131.710 | 1.113× | 1.010–1.232 | 96 |
| 8K | 确认 | 127.597 | 129.802 | 134.048 | 1.033× | 0.911–1.191 | 64 |
| 32K | 主面板 | 122.795 | 134.238 | 134.634 | 1.003× | 0.909–1.099 | 96 |
| 32K | 确认 | 112.744 | 117.795 | 129.446 | 1.099× | 0.960–1.254 | 64 |

只有 8K 主面板的这项比较区间完全高于 1。两个确认面板的区间都跨过 1，目前无法确认 V1 相对固定间隔有稳定优势。不同策略可能生成不同文本，配对表单列输出一致子集。固定 k=5 是一个共同参照。

- 主面板共 2,688 条，含 13 种投机策略和普通解码各三轮。确认面板共 1,856 条，含投机两轮和普通解码三轮。最后一批 `online-confirmation-r2` 计划 832 条，整批排除。未计入的题次不作失败处理。
- 本表包含 [12 月 13 日已发布的 896 条](../gdn_mtp_early_decision/timing.csv)。题号、输入与输出哈希、原始收据哈希和解码 token 数均已逐行核对。此次新增 3,648 条。两版相加会重复计数。
- [逐请求记录](prior/timing.csv) · [14 种方法完整汇总](prior/summary.csv) · [配对统计](prior/statistics.csv) · [20,800 对明细](prior/pairs.csv.gz) · [覆盖与缺口](prior/inventory.json)。解码时间从首个非空包之后计算，分子扣除首包 token。

## 同前缀回放与深度扩展

从 128 道开发题的 k=3 归档轨迹中锁定 2,892 个前缀，深度 k 对应 k+1 个目标验证位置。16 槽 ReplaySSM 测 k=1–7，32 槽测 k=1–15。轮换顺序，每档独立恢复状态并测三次，共 190,872 次。另有 7,920 次分项诊断。两档环形缓存分别有 2,882 和 2,852 个前缀通过严格筛选，保留全部样本及排除原因。

下表仅使用 32 槽严格子集。事后选择允许看到每种深度的实测耗时和提交数，最大化总提交数除以总时间。它衡量给定前缀和成本下的潜在空间，不能直接当作在线速度。

| 输入 | 前缀 | 最强固定 k | 固定 tok/s | 事后按题 tok/s | 事后逐轮 tok/s | 逐轮相对固定 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 1,382 | 5 | 124.859 | 134.456 | 172.100 | +37.836% |
| 32K | 1,470 | 6 | 121.348 | 131.405 | 168.872 | +39.163% |

32K 的 k=5 和 k=6 实测非常接近。这里的排名仅适用于本批开发前缀及测得的计时。

![固定前缀下的深度、吞吐和接受量](figures/fig01-fixed-depth.png)

- [原始扫描](analysis/scan-timing.csv.gz) · [分项计时](analysis/detail-timing.csv.gz) · [同深度下两种环形缓存](analysis/2-ring.csv) · [全部与严格子集](analysis/3-all-vs-strict.csv) · [固定深度](analysis/3-fixed.csv) · [额外一枚草稿的边际收益](analysis/4-marginal.csv) · [事后选择](analysis/5-oracle.csv) · [置信度分组](analysis/6-confidence.csv)。
- [开发题标识](analysis/development.csv) · [冻结前缀哈希](analysis/prefix-keys.json) · [各前缀检查结果](analysis/sample-distribution.csv) · [排除原因](analysis/exclusions.csv) · [分歧位置](analysis/disagreements.csv)。严格子集要求重复稳定、候选嵌套、提交单调、与固定参考一致，并避开终止边界。
- [来源交叉回放](cross-analysis/matrix.csv)使用两档共 16 道题，四种来源、每条轨迹八个位置。512 个回放点均重现来源分支的提交。13 种方法各三次，共 [19,968 次计时](cross-analysis/timing.csv.gz)。另附[来源收据哈希](cross-analysis/sources.csv)与[位置核验](cross-analysis/prefixes.csv)。
- [V1 组件消融](v1/7-8-ablation.csv)与[模拟检查价格](sensitivity/historical/9-simulated-price.csv)是离线分析。[两档成本校准](calibration/)独立保存。[新增留出集](planned/held-out-inputs.csv)只包含未来评测的题号、长度和哈希。图 1–7 的 PNG、PDF 和绘图数据见 [figures](figures/)。

## 环境与复算

Qwen3.5-9B 原生 MTP，BF16 权重与 KV，FP32 GDN ReplaySSM，完整草稿历史，目标验证和草稿延伸采用 32 路分组 Split-KV。SGLang 0.5.19，PyTorch 2.9.1+cu128，CUDA Graph，TP1，batch 1。原在线任务和扩展回放分别使用一张普通 RTX 4090，仅在同一任务和设备内配对。SPEED-Bench v1.1 使用 `fa4e669bee2a4393c56aa8ed05a7c667897f9590` 的 8K / 32K low-entropy 子集，贪心、关闭思考、自然 EOS、最多 4,096 个新 token。

从仓库根目录运行下列命令。脚本使用标准库复核公开文件的 SHA-256、在线分母与配对比值、两种深度扫描、按题和逐轮选择上限及交叉回放矩阵。原始提示、生成序列、权重、机器标识和运行日志留在私有归档。公开数据保留核验字段及哈希，不能由哈希还原生成文本。

```bash
python3 results/gdn_mtp_cost_aware_extended/verify.py
```
