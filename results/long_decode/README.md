# 双 RTX 4090 的强制定长计时

同一个 SGLang 入口，单请求、TP 1、decode CUDA Graph，确定性模式关闭。每种模型的四个配置在同一张卡上执行，使用该模型的 AIME26 第 30 题、seed 1。FP 保留浮点状态，其余用原坐标 LeapQuant rank-4 INT8 W16。B 采用完整历史 NEXTN，D 采用动态 RIFT。GDN 与 KDA 分配到不同 RTX 4090，两组都使用 82,432 的计时容量。

| 模型 | 配置 | 10,240 附近 tok/s | 40,960 附近 tok/s | 81,920 附近 tok/s |
|---|---|---:|---:|---:|
| GDN | FP 普通 | 45.01 | 39.73 | 34.52 |
| GDN | LeapQuant 普通 | 45.05 | 39.67 | 34.46 |
| GDN | B 完整 NEXTN | 92.88 | 55.75 | 53.84 |
| GDN | D 动态 RIFT | 88.82 | 67.02 | 62.78 |
| KDA | FP 普通 | 162.52 | 155.22 | 146.89 |
| KDA | LeapQuant 普通 | 159.47 | 152.27 | 144.29 |
| KDA | B 完整 NEXTN | 171.04 | 112.05 | 75.91 |
| KDA | D 动态 RIFT | 165.85 | 149.99 | 165.87 |

每个窗口用实际流式提交端点的 token 差除以墙钟时间差。窗口目标宽 2,048，投机批次跨界时保留实际端点。窗口不含 prefill、建图与 48-token 预热，计入窗口内的目标验证、草稿、提交和 RIFT 选块。每条计时强制生成到 81,920，`first_eos` 和 `contains_post_eos` 标注是否包含首个 EOS 之后的续生成。KDA RIFT 的 81,920 窗口含 EOS 后续生成。完整 NEXTN 在该窗口尚未到首个 EOS。此表是单题吞吐诊断。

[原始窗口端点](windows.jsonl) · [窗口复算与 D/B 比值](../summary.json) · [固定长度测速源码](../../deployment_variants/20261205/dual_4090_long_decode/)
