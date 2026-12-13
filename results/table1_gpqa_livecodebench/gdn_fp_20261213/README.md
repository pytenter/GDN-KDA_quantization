# LiveCodeBench · Qwen3.5-9B FP32 普通解码

| seed | 已评分 | 通过 | pass@1 | EOS | 长度截断 | 无效作答 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 182/182 | 99 | 54.396% | 121 | 61 | 61 |

逐题交叉核对显示，61 条无效作答都达到长度上限。其余 121 题中 99 题通过、22 题未通过。分母包含全部 182 道题，没有重复计入之前的阶段快照。

[逐题收据](cases.jsonl) · [汇总](summary.json) · [执行与复算](../../../deployment_variants/20261212/table1_fp_livecodebench/README.md)

使用 `livecodebench/code_generation_lite` 的 `release_v6`，revision 为 `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`。取 test 中 2025-01-01 至 2025-04-06 的题，含首尾。原始 FP32 递归状态，开启 thinking，temperature 0.6、top-k 20、top-p 0.95、min-p 0、presence penalty 0、repetition penalty 1。上下文 83,712，每题上限 81,920 个新 token。两份执行清单均核对为 FP32-AR、正式配置 1。

生成、输入与评分收据已按哈希核对。隔离判题器提交为 `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`，记录公开和隐藏测试数量。题面、生成程序和判题用例保留在实验环境。
