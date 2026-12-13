# GPQA Diamond 与 LiveCodeBench · seed 1

[2026-12-13 GDN FP32 普通解码](gdn_fp_20261213/README.md)已核验 LiveCodeBench 全部 182 题，99 题通过。下方保留早期快照。

[2026-12-11 快照](ordinary3_20261211/README.md)包含三个普通解码配置的当前结果和已停用配置的历史记录。

快照采集于北京时间 2026-12-08 22:01:44，覆盖五个运行站点。共核验 397/4,560 条评分。各配置的百分比使用当时已评分的题数作分母。

| 模型 | 任务 | 配置 | 正确 / 已评分 | 计划 | 长度截断 | 待评分 |
|---|---|---|---:|---:|---:|---:|
| Qwen3.5-9B | GPQA | FP32-AR | 60/77 | 198 | 1 | 0 |
| Qwen3.5-9B | GPQA | LQ-W16-NEXTN-full | 79/99 | 198 | 0 | 0 |
| Ling-3.0-tiny | GPQA | FP32-AR | 42/66 | 198 | 0 | 0 |
| Ling-3.0-tiny | GPQA | INT8-AR | 6/12 | 198 | 2 | 0 |
| Ling-3.0-tiny | GPQA | DAMP16-AR | 7/8 | 198 | 0 | 0 |
| Ling-3.0-tiny | GPQA | LQ-W16-AR | 44/69 | 198 | 0 | 0 |
| Ling-3.0-tiny | GPQA | LQ-W16-NEXTN-full | 50/66 | 198 | 1 | 0 |

完整配置与尚未生成的格子见 [汇总](summary.json)。同题比较要求同模型、同任务、同 seed、同题号和相同输入哈希，并保留普通解码与投机验证在采样顺序上的差异。各组尚未跑到同一批题，因此比较时使用汇总里的共同已评分题。

[公开逐题收据索引](cases.jsonl)保留题号、长度、终止原因、判分结果与哈希。题面、参考答案、完整作答及 LiveCodeBench 测试留在原运行环境。

[冻结配置](../../deployment_variants/20261208/table1_leapquant_bf/TABLE1_CONFIG.lock.json) · [生成和评分复现](../../deployment_variants/20261208/table1_gpqa_livecodebench/README.md)

```bash
python3 -B results/table1_gpqa_livecodebench/recompute.py --verify
```
