# GDN 的 FP32 ReplaySSM 实验

单张 RTX 4090 D，Qwen3.5-9B，SGLang 0.5.19，TP1，BF16 权重与注意力 KV，FP32 GDN 状态。Snapshot 和 Replay 共用引擎、原生 MTP 草稿、完整目标历史和 CUDA Graph，固定 3 个草稿候选与 4 个验证位置。

| 实验 | 有效测量 | 结果 |
|---|---:|---|
| GSM8K 整模型 | 18 轮，4,608 个请求 | [三个配置与两档 batch](table1-gsm8k.md) · [逐轮计时](gsm8k-repeats.json) |
| GDN 单层 | 77 个真实轨迹验证轮，每轮 32 个独立状态槽 | [状态写出与内核延迟](table2-gdn-layer.md) · [逐轮内核数据](layer.json) |
| SPEED-Bench | 64 个请求，两档输入各 16 个同题配对 | [8K、32K 的草稿耗时](table3-speedbench.md) · [同题吞吐比](speedbench-pairs.csv) |

batch 13 是在本次显存预算下通过实测的最大共同批量。Snapshot 在 batch 14 达到 KV 池容量限制。batch 13 有 19 个满批和一个 9 请求尾批，三组使用相同划分。Replay 相对 Snapshot 的配对纯解码收益为 **8.575%**，含 prefill 收益为 **8.138%**。batch 1 的纯解码收益为 **0.589%**。

第一层真实轨迹复制至 32 个状态槽。Replay 在 77 轮中有 23 轮合并，摊销后状态内核延迟从 535.140 降至 128.838 µs/层/轮。设备未提供 Nsight Compute DRAM 性能计数器权限。表内逻辑字节只核算完整状态。

32K 输入下，2K 草稿窗口把草稿前向从 12.897 降至 8.467 ms/轮，同时每轮提交由 3.319 降至 3.192。同题吞吐比中位数为 0.987。2K 预算含 4 个开头位置，临时草稿后缀另计。两组使用同样的稠密草稿 prefill 和 KV 分配。

固定候选的 19 轮核对覆盖四种接受前缀和 4 次合并，层 0 重建状态一致，验证 logits 峰值绝对差为 0.328125，76 个位置的 argmax 一致。自由生成时 Snapshot 和 Replay 在 batch 1 有 97/256 题分叉，在 batch 13 有 104/256 题分叉。GSM8K 固定生成 256 token，用于性能测量。准确率未测。

[版本、输入哈希与实际配置](protocol.json) · [收据核验](receipt-audit.json) · [固定候选核验](qualification.json) · [真实草稿读索引](window-audit.json) · [逐请求计时](measurements.jsonl.gz) · [分项诊断](stage-diagnostics.jsonl.gz) · [输出分叉](gsm8k-token-pairs.csv) · [复现实验](../../deployment_variants/20261211/gdn_replay_motivation/README.md)

```bash
python3 -B results/gdn_replay_motivation/recompute.py
```
