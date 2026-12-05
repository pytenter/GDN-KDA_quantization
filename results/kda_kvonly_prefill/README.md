# Ling KDA · 32K SPEED-Bench KV-only

同一张 RTX 4090，TP1、batch=1、实际 CUDA Graph 重放。四组均使用 SPEED-Bench v1.1 32K low-entropy 的固定 16 条提示，逐条核对了最终输入 token 哈希。原生 FP32 和 INT8 普通解码来自前一轮同卡计时。原版 DIRECT_F 与 KV-only DIRECT_F 来自同一轮新计时。每组单独预热，按真实 EOS 或 1,024-token 上限停止。

| 配置 | 正式请求 | 首 token 中位数 | 解码吞吐中位数 | 整题中位数 |
|---|---:|---:|---:|---:|
| FP_AR · 原生 FP32 KDA | 16 | 3.899 s | 120.04 tok/s | 10.048 s |
| DIRECT_AR · INT8 rank-4 W16 直接读出 | 16 | 3.899 s | 118.04 tok/s | 11.392 s |
| 原版 DIRECT_F · NEXTN + 目标引导刷新 | 16 | 4.379 s | 134.74 tok/s | 10.761 s |
| KV-only DIRECT_F | 16 | 3.954 s | **134.82 tok/s** | 10.346 s |

KV-only 在前四个 8,192-token 分块保留原投影、RoPE 和 BF16 KV 写入，绕过早期草稿注意力。最后一块仍走 RIFT 初选与原生单查询注意力。资格检查中五块实际写入的 KV、RIFT 首选、首轮草稿候选及目标提交逐项相等。正式计时与原版 DIRECT_F 的 16 条输出逐 token 一致，两组都进行了 4,058 轮验证并接受了 7,731 个草稿 token。

| KV-only DIRECT_F 相比 | 首 token 耗时变化 | 解码吞吐变化 | 整题耗时变化 | 整题更快 |
|---|---:|---:|---:|---:|
| FP_AR · 全部 | +57 ms | +12.2% | −6.2% | 13/16 |
| FP_AR · 输出一致 | +57 ms | +15.5% | −7.2% | 7/8 |
| DIRECT_AR · 全部且输出一致 | +57 ms | +14.2% | −7.1% | 12/16 |
| 原版 DIRECT_F · 全部且输出一致 | −424 ms | 基本持平 | −4.0% | 16/16 |

每列按同题求差或求比值后取中位数。整题耗时包含首 token 等待和后续解码。FP_AR 有 8 对输出发生分叉，较长和较短的实际输出均保留在全量统计中。判断同题整题收益时使用配对表。

从仓库根目录复算并核对发布结果。

```bash
python3 results/kda_kvonly_prefill/recompute.py --check
```

[逐题计时](timing.csv) · [配对明细](paired.jsonl) · [汇总](summary.json) · [KV 与首轮验证凭据](qualification.json) · [软件、协议与哈希](protocol.json) · [代码与复现](../../deployment_variants/20261205/kda_kvonly_prefill/)
