# Ling-3.0-tiny 四步递归训练

[中文报告](REPORT.md) · [部署与复算](../../deployment_variants/20261220/kda_fastmtp_20261220_1633/README.md) · [校验和](CHECKSUMS.sha256)

A 为原始草稿，S1 与 R4 共享监督位置。两档共 246 个固定前缀，每个头各跑一次。R4 比 S1 在 8K 和 32K 的前五枚中平均多连续接受 0.535 和 0.630 枚。首枚命中未提升。

| 证据 | 覆盖 |
|---|---|
| [训练](training.csv) · [损失](loss.csv) · [配置](training.json) | S1 和 R4 各 256 次更新 |
| [逐起点记录](native_scores.csv) · [质量](quality.csv) · [区间](effects.csv) | 三个头共 738 条 |
| [逐请求](speed_requests.csv) · [各遍](speed_reps.csv) · [汇总](speed_summary.csv) | GPU 0 上 A 和 R4 各五档深度，每档 32 题 × 3 遍，共 960 条 |
| [离线决策](offline_summary.csv) · [候选分支](offline_branches.csv) · [验证成本](offline_cost.csv) | A 与 R4 共 492 个起点，离线模拟与自然生成分列 |

[后续训练消融](../kda_fastmtp_ablation_20261220_1848/REPORT.md)在另一张卡上重测了原 R4。两次实验各自使用同卡对照。
