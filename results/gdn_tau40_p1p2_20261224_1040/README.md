# Qwen3.5-9B / 4B · TAU40 对冻结固定深度

[中文报告](REPORT.md) · [论文表格 PDF](tables.pdf) · [LaTeX](tables.tex) · [六组主结果](primary.csv) · [复算说明](REPRODUCE.md) · [部署与实验入口](../../deployment_variants/20261224/gdn_tau40_p1p2_20261224_1040/)

两张 RTX 4090 共完成 9,408 条请求。P1 对每种模型和任务独立扫描 15 个固定深度，P2 在与 P1 分开的题单上对照冻结的最佳固定深度。六组解码收益在 Bonferroni 校正后区间下界均大于零。

| 模型 | MT-Bench k | GSM8K k | HumanEval k | TAU40 综合解码收益 [95% CI] | 综合端到端收益 [95% CI] |
|---|---:|---:|---:|---:|---:|
| 9B | 3 | 5 | 8 | +7.215% [+6.359%, +8.064%] | +5.501% [+4.641%, +6.357%] |
| 4B | 3 | 5 | 7 | +6.123% [+5.621%, +6.625%] | +4.701% [+4.224%, +5.163%] |

两卡、三项任务分别等权取几何平均。上表给出逐项 95% 区间。使用 10,000 次按题配对重采样，MT-Bench 双轮对话作为一个单位。每题每种方法只测一遍，区间反映题目抽样的不确定性。实验评估吞吐和相对同卡普通解码的输出一致性，未评估作答质量。

| 阶段 | 请求数 | 实验材料 |
|---|---:|---|
| P1 选深 | 3,264 | [固定深度曲线](P1-depth.svg) · [排名](P1/stats/depth.csv) · [冻结记录](fixed.lock.json) · [GPU 0](P1/gpu0.csv) · [GPU 1](P1/gpu1.csv) |
| P2 新题复核 | 6,144 | [八方法吞吐](P2/stats/rates.csv) · [配对区间](P2/stats/effects.csv) · [跨任务汇总](P2/stats/average.csv) · [GPU 0](P2/gpu0.csv) · [GPU 1](P2/gpu1.csv) |

[深度分布](depth_distribution.csv) · [每轮交付和耗时](decomposition.csv) · [机制分析](mechanism.csv) · [方法顺序](order.csv) · [异常与恢复](ANOMALIES.md)

在本目录执行 `OPENBLAS_NUM_THREADS=1 python3 -B src/recompute.py`。原始归档的 [校验和](CHECKSUMS.sha256) 覆盖服务器导出的源码与数据。README、PDF 和 Git 属性随发布另附。逐轮及流式包文件只包含计数、动作和时间，原始输入、生成内容及权重留在授权机器上。
