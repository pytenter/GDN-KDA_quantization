# RTX PRO 6000 上的 Ling KDA 4K 三路对照

在一张 RTX PRO 6000 Blackwell Server Edition 96 GB 上，使用同一个 SGLang 入口，完成了 27/27 条满批解码计时。权重和 MLA KV 为 BF16，输入为 4,096 token，TP1，普通解码。每条计时包含 64 次真实满批 CUDA Graph 回放。两个 INT8 版本均每请求写回 4 次。每档每路测三次，吞吐取中位数，速度比先按同轮配对再取中位数。

| Batch | 原生 FP32 tok/s | 旧 LeapQuant W16 tok/s | TileLang 直接读出 tok/s | 新版 / 旧版 | 新版 / FP32 |
|---:|---:|---:|---:|---:|---:|
| 32 | 1987.975 | 1957.041 | 1988.296 | 1.016× | 1.000× |
| 128 | 5495.753 | 5566.188 | 5725.143 | 1.028× | 1.042× |
| 256 | 7827.582 | 8108.730 | 8385.584 | 1.034× | 1.069× |

Batch 256 时，TileLang 新版比旧版快 3.414%，比 FP32 快 6.926%。三轮相对 FP32 的增幅为 6.854%–7.195%。Batch 32 的相对 FP32 范围跨过 1。单层 CUDA event 诊断中，batch 256 的完整 W16 从 282.663 降到 201.775 µs/步。 [逐轮计时](timing.csv) · [配对明细和范围](summary.json) · [单层诊断](numerics/layer_fixture.json)

## 数值核验

- **真实层同状态**。在真 batch 2 的固定轨迹上，普通步读出最大相对 L2 为 0.001441%，更新向量最大相对 L2 为 0.000011%。逐通道衰减一致，8 次第 16 步的输出及物理检查点逐元素一致。 [逐步记录](numerics/real_layer.json)
- **整模型固定续写**。128 个位置的最高分 token 一致。新旧版 logits 的相对 L2 分别为 3.152% 和 2.710%。公开证据保留初测的 2% 直接差异检查以及同状态复核与共同 FP32 参考。新旧版各自重放均逐元素一致。 [初测](numerics/initial_logits_check.json) · [最终核验](numerics/fixed_logits.json) · [重放对照](numerics/replay_controls.json)
- **正式贪心输出**。新旧 LeapQuant 的输出哈希有 1,008/1,248 条一致。各档分别为 87/96、315/384、606/768。固定轮数下允许越过 EOS 保持满批。 [输出哈希与 W16 写回收据](receipts.jsonl)

## 复算与复跑

从仓库根目录执行。

```bash
python3 results/kda_pro6000_4k_tilelang/recompute.py
```

该命令从闭合收据和逐轮计时复算九个配对，核对输入哈希、活跃 batch、Graph 步数、W16 写回、输出哈希与源文件哈希。复跑需要已有的模型文件与 SPEED-Bench 数据，可用下列部署说明中的命令重建。 [复跑命令与 GPU 源码](../../deployment_variants/20261206/kda_pro6000_4k_tilelang/README.md) · [实际配置与源哈希](manifest.json)
