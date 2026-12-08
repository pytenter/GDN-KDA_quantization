# GDN 8K 共享 KV 与一次扫描刷新

同一张 RTX PRO 6000 Blackwell Server Edition，600 W，SM120，TP1。Qwen3.5-9B，8,192-token 固定输入，真实 batch 32，vLLM 0.30.0、TileLang 0.1.12，作者 LeapQuant rank-4 INT8 W16。每次计量 64 个满批解码轮的实提交 token，计入实际刷新、验证和 W16 写回。B 与 F 均使用目标 CUDA Graph，F 另回放三个草稿 Graph。

| 配置 | 实提交 tok/s 中位数 | ms/轮中位数 | 每请求每轮提交 token |
| --- | ---: | ---: | ---: |
| 完整草稿 B | 2701.227 | 39.016 | 3.293 |
| 共享 KV 2K F | 2619.148 | 39.290 | 3.216 |
| 共享 KV 2K F + 一次扫描刷新 | 2655.417 | 38.753 | 3.216 |

一次扫描相对共享 KV F 的同轮吞吐变化为 +1.301%、+1.385%、+1.403%。每轮节省的配对中位数为 0.537 ms。相对 B 的吞吐配对中位数为 −1.692%。优化后的 F 一轮比 B 短约 0.263 ms，每请求每轮少提交约 2.36% 的 token。

在 8,313-token 历史的独立排名测例中，耗时中位数从 2.445 ms 降到 1.889 ms。模型正式计时里的每次刷新继续使用目标最后一个已接受 query，固定 2K 预算和原来的刷新间隔。双请求核验中三次实际刷新与旧排序选位完全一致，两条请求的 token、每轮接受长度和末次选块也一致。batch 32 的 96 条新旧 F 请求收据具有相同的输出起点、token 数与哈希。

前两次刷新版尝试的计时区间含新内核的首次加载。正式报表采用把加载移至预热后的重测，复用同卡同输入且已完成的对照。最终 9 个计时区间无 JIT 或 autotuning 警告。两次被排除的计时在服务器保留。

[逐次计时](timing.csv) · [配对汇总](summary.json) · [刷新与模型核验](qualification/model-with-refresh.json) · [计时区间审计](timed_jit_audit.json) · [复现命令](../../deployment_variants/20261207/pro6000_vllm_lq_fast_f_stage0/README.md) · [共享 KV 单项试验](../pro6000_gdn_8k_stage0/README.md)
