# Qwen3.5-4B 自适应 MTP 全深度复核

[中文报告](REPORT.md) · [论文六表 PDF](tables/paper/tables.pdf) · [LaTeX 和 CSV](tables/paper/) · [复算说明](REPRODUCE.md) · [实验代码](../../deployment_variants/20261223/gdn_4b_512_20261223_1354/)

在 32 道开发题上，原版 C5-11（M1）相对从 Fixed-1～15 中四折选出的固定深度，解码吞吐提升 **15.879%**，端到端吞吐提升 **13.545%**。新增 512 条与[前一轮 224 条](../gdn_4b_m1_32_20261221_2314/)合计 736 条，每题 23 条。两卡各 368 条，704 条投机请求逐 token 匹配同卡 A1。24 条漂移复测另计。

| 输入 | M1 解码 tok/s | 折外固定解码 tok/s | M1 配对收益 | 95% 区间 | 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| 8K | 237.599 | 202.015 | +17.602% | +12.821%～+29.234% | 15 / 0 / 1 |
| 32K | 229.406 | 200.835 | +14.182% | +10.000%～+24.306% | 16 / 0 / 0 |
| 综合 | 232.713 | 201.320 | +15.879% | +13.105%～+23.836% | 31 / 0 / 1 |

绝对吞吐取首包后总交付量除以总解码时间。相对收益先按物理卡和输入档求速率比，再取等权几何平均。每次按题配对重采样后重新选择深度，共 10,000 次。9B 仅复算历史数据。结果适用于这批已曝光的开发题。

[新旧批次复测](tables/drift_summary.csv)的整体解码速率偏移为 −0.801%，M1 在八道复测题上平均偏移 −1.579%。M2 仅替换为冻结的 4B 价格，综合解码相对 M1 为 −1.903%。其中 8K 的 −0.784% 在漂移范围内，无法确认方向。区间反映题目抽样波动，未校正跨批偏移。

![固定深度曲线](tables/paper/fixed_curve.png)

## 数据与核验

| 内容 | 文件 |
|---|---|
| 分卡和覆盖 | [512 条任务](plan/jobs_512.csv) · [24 条控制](plan/controls_24.csv) · [双卡计数](tables/coverage.csv) |
| 正式数据 | [逐请求](data/4B/requests.csv) · [逐轮](data/4B/rounds.csv.gz) · [分包计时](data/4B/packets.csv.gz) |
| 结果 | [4B 主表](tables/paper/Main4B.csv) · [4B 与 9B](tables/paper/Matched.csv) · [定价消融](tables/paper/Table5.csv) · [耗时分解](tables/paper/Breakdown.csv) |
| 统计 | [配对](tables/4B/paired.csv) · [各折选深](tables/4B/selection.csv) · [置信区间](tables/effects.csv) · [漂移敏感项](tables/sensitive.csv) |
| 正确性 | [A1 一致性](data/4B/equivalence.csv) · [资格审计](data/4B/gate512.json) · [运行环境](data/4B/environment.json) · [异常及恢复](ANOMALIES.md) |
| 复算 | [独立核对](tables/4B/independent.json) · [重建摘要](REBUILD.json) · [校验和](CHECKSUMS.sha256) |

在本目录使用 Python 3.12 和 NumPy 1.26.4 核验。完整复算请使用检出副本，避免改动原始文件。

```bash
shasum -a 256 -c CHECKSUMS.sha256
python3 -B plan/check_512.py --repo ../.. --new data/4B/requests_new.csv
python3 -B scripts/independent.py 4B 9B
```
