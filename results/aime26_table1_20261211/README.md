# AIME26 Table 1 · Canonical30，seed 1–3

同一模型按各自冻结协议统计。早期六组的投机目标状态为原生 C128 或 R128 W16。后续 B/F 使用 LeapQuant rank-4 INT8 W16 目标状态。每格为正确数 / 已评分数。

| 模型与版本 | 配置 | Seed 1 | Seed 2 | Seed 3 | 合计 | 计划 |
|---|---|---:|---:|---:|---:|---:|
| GDN 早期六组 | FP32 普通解码 | 25/30 | 27/30 | 23/30 | 75/90 | 90 |
| GDN 早期六组 | 原生 C128 INT8 普通解码 | 12/30 | 12/30 | 11/30 | 35/90 | 90 |
| GDN 早期六组 | DAMP16 普通解码 | 22/30 | 23/30 | 24/30 | 69/90 | 90 |
| GDN 早期六组 | LeapQuant W16 普通解码 | 22/30 | 24/30 | 25/30 | 71/90 | 90 |
| GDN 早期六组 | 原生 C128 W16 · NEXTN 完整草稿 | 26/30 | 23/30 | 23/30 | 72/90 | 90 |
| GDN 早期六组 | 原生 C128 W16 · NEXTN 2K 目标引导 | 21/30 | 22/30 | 23/30 | 66/90 | 90 |
| KDA 早期六组 | FP32 普通解码 | 25/30 | 22/30 | 24/30 | 71/90 | 90 |
| KDA 早期六组 | 原生 R128 INT8 普通解码 | 10/30 | 12/30 | 12/30 | 34/90 | 90 |
| KDA 早期六组 | DAMP16 普通解码 | 24/30 | 24/30 | 22/30 | 70/90 | 90 |
| KDA 早期六组 | LeapQuant W16 普通解码 | 21/30 | 25/30 | 23/30 | 69/90 | 90 |
| KDA 早期六组 | 原生 R128 W16 · NEXTN 完整草稿 | 19/30 | 15/30 | 16/30 | 50/90 | 90 |
| KDA 早期六组 | 原生 R128 W16 · NEXTN 2K 目标引导 | 21/29 | 12/20 | 8/13 | 41/62 | 90 |
| GDN LeapQuant 投机 | LeapQuant W16 · NEXTN 完整草稿 | 27/30 | 24/30 | 11/12 | 62/72 | 90 |
| GDN LeapQuant 投机 | LeapQuant W16 · NEXTN 2K 目标引导 | — | — | — | — | 90 |
| KDA LeapQuant 投机 | LeapQuant W16 · NEXTN 完整草稿 | 21/30 | 22/30 | — | 43/60 | 90 |
| KDA LeapQuant 投机 | LeapQuant W16 · NEXTN 2K 目标引导 | — | — | — | — | 90 |

早期 GDN 六组覆盖 540/540，早期 KDA 六组覆盖 512/540。KDA 缺少 28 个原生 2K 投机题次。新版 LeapQuant B 各复用 60 条历史评分。GDN 的 B 另有 12 条 seed 3 新评分。两个模型的新版 F 都尚无验证过的评分。

[逐题记录](cases.jsonl) · [种子、长度与配对汇总](summary.json) · [协议哈希](manifest.json) · [修正后的 B/F 冻结实现](../../deployment_variants/20261208/table1_leapquant_bf/README.md)

```bash
python3 -B results/aime26_table1_20261211/recompute.py --verify
```
