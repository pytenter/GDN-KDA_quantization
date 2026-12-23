# Qwen3.5-9B 与 4B 的自适应 MTP 组件消融

[中文报告](REPORT.md) · [英文论文表格](paper.pdf) · [384 条逐题结果](receipts_384.csv) · [配对统计](check_effects.csv) · [复算说明](REPRODUCE.md) · [实验代码](../../deployment_variants/20261223/gdn_ablation384_20261223_1607/)

在同一批 32 道开发题上完成 384 次自然生成，全部与各自同卡的普通解码逐 token 一致。相对保留相同判断路径的静态预测，动态预测使 9B、4B 综合解码吞吐分别提升 **18.577%** 和 **17.230%**。提前锁定和一步补齐均有正收益。硬件定价未超过历史 0.4 阈值，4B 改用专属价格后吞吐下降 1.888%。

| 解码吞吐对照 | 9B 综合收益（95% 区间） | 4B 综合收益（95% 区间） |
|---|---:|---:|
| 动态预测，M1 / STATIC | +18.577% [15.937, 20.952] | +17.230% [14.779, 19.991] |
| 硬件定价，M1 / TAU40 | −0.233% [−0.476, 0.129] | −0.282% [−0.444, −0.119] |
| 提前锁定，C500 / NOLOCK | +1.470% [1.079, 2.150] | +1.475% [0.746, 2.062] |
| 一步补齐，M1 / C500 | +1.038% [0.765, 1.449] | +2.850% [2.212, 3.692] |

4B 同批复核中，M1 相对 Utility-V3 提升 2.553%。每题每方法只测一次。各项收益按设备和输入档先配对再取等权几何平均。区间来自按题分层的 10,000 次 Bootstrap。多重比较校正、微小差异的计时限制和全部负结果见报告。

- [实验队列](plan/jobs_384.csv)、[执行清单](data/execution.csv)、[运行环境](data/environment.json)与[资格检查](data/gate.json)
- [逐轮动作和耗时](data/rounds.csv.gz)、[流式包计数与时间](data/packets.csv.gz)、[独立复算](scripts/analyze.py)
- [各档吞吐](tables/throughput.csv)、[控制器开销](tables/controller.csv)、[交付量与轮时分解](tables/decomposition.csv)、[动作差异](tables/actions_matched.csv)
- [LaTeX 三线表](tables.tex)、[异常记录](ANOMALIES.md)、[组件建议](DECISIONS.md)与[文件校验和](CHECKSUMS.sha256)

本轮两张 RTX 4090 各执行 192 条。公开文件含题目键、哈希和计时统计。原始文本、生成 token、模型权重及私有运行日志留在授权环境。
