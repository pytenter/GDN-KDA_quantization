# GPQA Diamond 与 LiveCodeBench · 2026-12-11 快照

两模型各保留 FP32 普通解码、原生 INT8 逐 token 写回和 LeapQuant rank-4 INT8 W16 普通解码。全部使用 seed 1 和冻结输入。GPQA 的 1,188 个计划题次已全部评分。LiveCodeBench 的 1,092 个计划题次已生成 192 个，其中 114 个已评分，78 个等待评分。

| 模型 | 任务 | 配置 | 已生成 / 计划 | 正确 / 已评分 | 截断 |
|---|---|---|---:|---:|---:|
| Qwen3.5-9B | GPQA Diamond | FP32-AR | 198/198 | 159/198 | 2 |
| Qwen3.5-9B | LiveCodeBench | FP32-AR | 15/182 | — | 6 |
| Qwen3.5-9B | GPQA Diamond | INT8-AR | 198/198 | 103/198 | 70 |
| Qwen3.5-9B | LiveCodeBench | INT8-AR | 0/182 | — | 0 |
| Qwen3.5-9B | GPQA Diamond | LQ-W16-AR | 198/198 | 155/198 | 2 |
| Qwen3.5-9B | LiveCodeBench | LQ-W16-AR | 56/182 | 12/24 | 23 |
| Ling-3.0-tiny | GPQA Diamond | FP32-AR | 198/198 | 137/198 | 2 |
| Ling-3.0-tiny | LiveCodeBench | FP32-AR | 72/182 | 26/55 | 3 |
| Ling-3.0-tiny | GPQA Diamond | INT8-AR | 198/198 | 81/198 | 27 |
| Ling-3.0-tiny | LiveCodeBench | INT8-AR | 0/182 | — | 0 |
| Ling-3.0-tiny | GPQA Diamond | LQ-W16-AR | 198/198 | 133/198 | 1 |
| Ling-3.0-tiny | LiveCodeBench | LQ-W16-AR | 49/182 | 18/35 | 4 |

已停用的 DAMP16、完整草稿和 2K 目标引导保留为历史记录。GPQA 已评分 830 条，LiveCodeBench 已评分 54 条。汇总中保留两个实验范围，并按相同题号、seed 和输入哈希计算共同题。LiveCodeBench 的当前通过数只对应已评分子集。

逐题索引公开题号、状态、长度、哈希和判分。数据集版本、评分器和命令在复现文档中。

[逐题数据](cases.jsonl) · [完整汇总和配对](summary.json) · [冻结输入及来源](manifest.json) · [运行与评分复现](../../../deployment_variants/20261208/table1_gpqa_livecodebench/README.md) · [2026-12-08 快照](../README.md)

```bash
python3 -B results/table1_gpqa_livecodebench/ordinary3_20261211/recompute.py --verify
```
