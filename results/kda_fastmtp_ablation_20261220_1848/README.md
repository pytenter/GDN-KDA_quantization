# Ling-3.0-tiny 递归深度与损失权重消融

[中文报告](REPORT.md) · [部署与复算](../../deployment_variants/20261220/kda_fastmtp_ablation_20261220_1848/README.md) · [校验和](CHECKSUMS.sha256)

GPU 1 上以重新测量的原 R4 为对照。R8、β=0.8、峰值学习率 2e-5 在四折选深后综合解码吞吐提升 1.875%，含预填充提升 1.546%。两档均选每轮提议三枚。结论限于已曝光开发题。

| 证据 | 覆盖 |
|---|---|
| [训练进度](progress.csv) · [网格](grid.csv) · [三种子](three_seeds.csv) | 34 次训练 |
| [逐起点记录](native_scores.csv) · [质量](quality.csv) · [早停](short_chain.csv) | 三个头 × 246 起点，共 738 条同前缀记录 |
| [逐请求](requests.csv) · [原始计时](natural.csv) · [批次核验](verification.json) | 3 个头 × 5 档深度 × 32 题 × 3 遍，共 1,440 条 |
| [固定深度](fixed.csv) · [四折](crossfit.csv) · [排名](ranking.csv) · [选择结果](decision.json) | 分层按题配对，10,000 次重采样 |

[首轮四步递归训练](../kda_fastmtp_20261220_1633/REPORT.md)独立列出。
