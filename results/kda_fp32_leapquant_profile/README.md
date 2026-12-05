# Ling-3.0-tiny 单请求 FP32 与 LeapQuant W16 配对测速

在同一张 RTX 4090 上比较 SGLang 0.5.19 的原生 Triton FP32 KDA 状态和物理 INT8 LeapQuant rank-4 W16。两组使用普通解码、TP1、batch=1、原始坐标的目标状态、相同 BF16 权重和注意力 KV。表中为配对中位数。

| 测量 | 原生 FP32 | LeapQuant W16 | LeapQuant / FP32 吞吐 |
|---|---:|---:|---:|
| 第 0 个 KDA 层 | 3.78 µs/token | 12.25 µs/token | 0.309× |
| 整模型 4,096 生成历史 | 165.45 tok/s | 162.37 tok/s | 0.981× |
| 整模型 40,960 生成历史 | 155.15 tok/s | 152.21 tok/s | 0.981× |

单层从同一份真实 FP32 prefill 末态出发，用相同投影和门控输入，六个交错配对各测 256 步。原生重放逐元素复现实机读出。LeapQuant 在第 16 步的整数倍写回 16 次，整体读出相对 L2 误差为 0.1764%。独立 CUDA event 诊断中，LeapQuant 的第 1–4、12–15、16 步分别为 11.26、16.38 和 32.77 µs/token。

整模型每个长度三个交错配对。前缀为 AIME26 第 30 题 seed 1 的题面拼接对应数量的真实归档生成 token。两组消费同一段 32 个预热和 256 个计时 token，均在首次 EOS 前。计时窗口实际重放 CUDA Graph，包含正常 decode 和 W16 写回。模型加载、prefill、建图和预热位于计时窗口之外。

[配置与输入哈希](protocol.json) · [单层逐次计时](layer_timing.jsonl) · [窗口阶段诊断](window_diagnostic.jsonl) · [整模型逐次计时](engine_timing.csv) · [配对范围与汇总](summary.json)
