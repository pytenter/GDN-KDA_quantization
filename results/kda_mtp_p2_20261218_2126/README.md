# Ling-3.0-tiny / KDA 的原生 MTP 深度实验

[中文结论与统计区间](SUMMARY.md) · [完整报告及五张图](REPORT.md) · [源码与复算](../../deployment_variants/20261218/kda_mtp_p2_20261218_2126/README.md) · [运行环境](manifest.json)

本轮使用一张普通 RTX 4090，TP1，batch 1。32 道已曝光的 SPEED-Bench v1.1 开发题分为四组，每题跑两遍。未评估独立留出集。每轮提出 k 枚草稿，目标验证 k+1 个位置。

| 阶段 | 问题 | 主要数据 |
|---|---|---|
| P2.1 | 数值路径和后端能否对齐 | [同快照](T1_common.csv) · [状态核验](seed_check.csv) · [四路吞吐](T2.csv) · [短诊断](T2_backend.csv) |
| P2.2 | 自然生成使用多少枚草稿 | [逐请求](natural.csv) · [逐轮统计](natural_rounds.jsonl.gz) · [15 档扫描](T3.csv) · [配对区间](T3_paired.csv) · [分组敏感性](T3_sensitivity.csv) |
| P2.3 | 多猜一枚的成本 | [分项](profiles.csv) · [成本曲线](T4_curve.csv) · [按题交叉验证](T4_fits.csv) |
| P2.4 | 同前缀下事后选深度的上限 | [严格配对](strict_branches.csv) · [含尾部](all_branches.csv) · [上限](T5.csv) · [动作](oracle_actions.csv) |
| P2.5 | 哪些位置值得多猜 | [特征](features.csv) · [标签](labels.csv) · [接受概率](T6_survival.csv) · [边际代价](T6_extra.csv) |
| 完整性 | 运行、失败与重复核查 | [进程](T7_attempts.csv) · [状态](T7_buffers.csv) · [图](T7_graphs.csv) · [独立复算](independent_check.json) · [校验和](SHA256SUMS) |

## 如何解读

- A0 和 N3 沿用原版算术。A1 为统一数值后的普通解码，B01–B15 为同数值定义下的 ReplaySSM。960 条固定深度请求全部对齐 A1。A1 与 A0 仅在 9/32 题上输出完全一致。
- P2.1 与 P2.2 共用 A1、B03 请求，去重后共 1,152 条。8K 最佳固定 k 为 2，32K 为 3。各档吞吐按总交付量除以总耗时计算，保留 EOS 和触顶样本。
- 严格回放有 31 题、223 个起点、10,035 条计时。每轮事后选深度比最佳固定深度高 17.184%。该比值使用真实接受结果，只描述这些前缀上的机会空间。自然生成、同前缀分支和分项测量分表统计。
- 公开文件只含题号、摘要和统计。逐轮压缩文件保留深度、推进量和图形状等计数。特征表删除了草稿 token ID，GPU 与图对象 ID 已化名。完整题目、原始模型输出、权重和运行日志留在私有归档。
