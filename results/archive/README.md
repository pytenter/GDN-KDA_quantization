# 历史实验归档

- [KDA 176K](kda_176k/aime26_cases.csv) 保存 9 个混合精度配置、0C/0D 与旧投机面板的逐题结果。早期没有动态刷新选块的旧 D 单独标为 withdrawn。两段 B 的独立记录保留原来源标签。
- [GDN 混合精度与 Hadamard](mixed_precision/aime26_cases.csv) 保存八配置、W16 0B 和最小二乘补跑。16 条原数值失败有独立失败行，LS 的评分保留对应失败哈希。
- [较早的 FP 256K 与 PACE](controls/aime26_cases.csv) 来自既有逐题归档。已通过结果哈希确认的 360 条重复引用使用 [别名](controls/aliases.json)。
- [历史测速](throughput/prior_observed_metrics.jsonl) 保存先前已观测的 TPS、样本数和适用窗口。最新 10K/40K/80K 定长窗口单列。AIME 自然作答的可取时间字段随逐题文件保留。

176K 与 256K 的上下文预算不同。旧运行的设备和入口以各项证据为准。
