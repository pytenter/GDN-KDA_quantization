# GDN 8K 草稿首阶段共享 KV

同一张 RTX PRO 6000 Blackwell Server Edition，单卡 TP1，batch 32，8,192-token 固定前缀。Qwen3.5-9B、vLLM 0.30.0、TileLang 0.1.12、作者 LeapQuant rank-4 INT8 W16，三轮交错配对。每次实测 64 个满批解码轮，计时包含写回、校验、刷新和提交。模型加载、预填充、预热和捕图排除在外。

| 配置 | 实提交 tok/s 中位数 | ms/轮中位数 | 每请求每轮提交 token |
| --- | ---: | ---: | ---: |
| 完整草稿 B | 2707.539 | 38.925 | 3.293 |
| 快版 2K F | 2613.419 | 39.376 | 3.216 |
| 候选共享 2K F | 2626.598 | 39.179 | 3.216 |

候选共享相对快版 F 的三轮配对为 +0.974%、−0.228%、+0.585%，中位数 +0.585%。相对完整草稿 B 的配对中位数为 −3.037%。快版 F 和共享 F 在三个重复的 96 条请求收据中有相同的输出起点、token 数和输出哈希。两条真实请求的短测逐轮提交 token、接受长度与末次选块完全一致。作者 W16 回滚用独立的 GPU 夹具核实。

[9 次原始计时索引](timing.csv) · [配对结果](summary.json) · [真实请求核验](qualification/model-replay.json) · [W16 回滚核验](qualification/gdn-rollback.json) · [复现命令](../../deployment_variants/20261207/pro6000_vllm_lq_fast_f_stage0/README.md)
