# 2026-12-24 · Qwen3.5 自适应投机解码

## 12 月 24 日 · Qwen3.5-9B 和 4B 的九档阈值敏感性

[实验索引](../../results/gdn_tau_sensitivity_20261224_234555/INDEX.md) · [中文主表](../../results/gdn_tau_sensitivity_20261224_234555/tables/REPORT.md) · [阈值差异与区间](../../results/gdn_tau_sensitivity_20261224_234555/SUPPLEMENT.zh.md) · [逐请求计时](../../results/gdn_tau_sensitivity_20261224_234555/paired_times.csv) · [代码与复算](gdn_tau_sensitivity_20261224_234555/)

两张 RTX 4090 共完成 960 条正式请求。四基准等权解码吞吐下，统一使用 τ = 0.40 比各模型九档中的观察最高点低 0.642%（9B）和 0.147%（4B）。每档每任务 8 个已曝光样本，结果用于探索。

## 12 月 24 日 · Qwen3.5-9B 和 4B 的 TAU40 四基准组件消融

[实验索引](../../results/gdn_tau40_4bench_20261224_1953/) · [中文报告](../../results/gdn_tau40_4bench_20261224_1953/REPORT.md) · [吞吐与逐轮指标](../../results/gdn_tau40_4bench_20261224_1953/tables/rates.csv) · [配对增益与区间](../../results/gdn_tau40_4bench_20261224_1953/tables/effects.csv) · [代码与复算](gdn_tau40_4bench_20261224_1953/)

双 RTX 4090 共完成 4,160 条新请求，3,328 条投机输出均与同卡普通解码逐 token 一致。按四基准等权汇总，动态预测相对静态曲线的解码增益为 **9B +12.209%、4B +12.233%**。统一停止相对同时关闭锁定和补齐的增益为 **9B +2.550%、4B +5.328%**。分母不同，两项不可相加。SPEED-Bench 使用已曝光开发题。

## 12 月 24 日 · Qwen3.5-9B 与 4B 的 TAU40 固定深度选型和新题复核

[实验索引](../../results/gdn_tau40_p1p2_20261224_1040/) · [中文报告](../../results/gdn_tau40_p1p2_20261224_1040/REPORT.md) · [论文表格](../../results/gdn_tau40_p1p2_20261224_1040/tables.pdf) · [六组结果](../../results/gdn_tau40_p1p2_20261224_1040/primary.csv) · [八方法数据](../../results/gdn_tau40_p1p2_20261224_1040/P2/stats/rates.csv) · [复算与部署](gdn_tau40_p1p2_20261224_1040/)

P1 扫描 Fixed-1～15 并冻结六个深度。P2 在 320 道新题或对话上比较八种方法。相对冻结固定深度，TAU40 在三个任务上的综合解码吞吐提升 **9B +7.215%、4B +6.123%**。两个阶段合计 9,408 条请求。
