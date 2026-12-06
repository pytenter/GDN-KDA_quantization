# RTX PRO 6000 · Qwen3.5-9B / GDN 的 4K 纯解码

在单张 RTX PRO 6000 Blackwell Server Edition（600 W）和 vLLM 0.30.0 上，配对比较原生 FP32 GDN 递归状态与 LeapQuant rank-4 INT8 W16。两组都用 BF16 模型权重和 BF16 注意力 KV，TP1，普通贪心解码。共核验 18/18 条正式计时，每档三对。

| Batch | FP32 整卡 tok/s | LeapQuant 整卡 tok/s | 配对倍数中位数 | 三轮范围 | 论文参照 |
|---:|---:|---:|---:|---:|---:|
| 32 | 1,389.238 | 1,469.646 | 1.053× | 1.046–1.058× | 1.08× |
| 128 | 2,748.551 | 3,139.861 | 1.151× | 1.104–1.162× | 1.21× |
| 256 | 3,193.746 | 3,791.368 | 1.185× | 1.170–1.191× | 1.27× |

各配置的吞吐是三次计时的中位数。加速比先用同一重复轮次的 LeapQuant 吞吐除以 FP32 吞吐，再取中位数。Batch 256 是本轮实测吞吐最高的一档。论文列取图 8 的 Qwen-9B / PRO 6000 子图，用作外部参照。 [LeapQuant 图 8](https://arxiv.org/pdf/2609.38166v3#page=9)

输入各为 4,096 token。每次 prefill 后预热至少 8 个输出 token，正式计时覆盖 64 个连续解码步，包含四个 W16 周期。每步均核验实际活跃请求数等于表中 batch，CUDA Graph 实际重放 64 次，抢占数为 0。计时在两端同步 GPU，覆盖正常解码和状态写回，排除 prefill、编译、建图和预热。忽略 EOS 以维持满批。三档测量窗口的上下文范围分别为 4,104–4,183、4,104–4,231、4,104–4,297 token。

Batch 256 的 LeapQuant 第 2 次原尝试在 FlashInfer GDN prefill 预热时显存不足，发生在正式计时前。第 2、3 轮在独立的 vLLM 编译缓存目录完成，保留原引擎参数和输入。18 条有效计时均有退出码 0 的收据。

从仓库根目录复算公开表格及核验逐轮收据。

```bash
python3 results/gdn_pro6000_4k/recompute.py
```

[正式汇总](4k-summary.csv) · [逐轮计时与 PyTorch 峰值显存](4k-timing.csv) · [有效轮次及存档哈希](receipts.jsonl) · [运行清单](manifest.json) · [题号和输入哈希](inputs.json) · [GPU 复现](../../deployment_variants/20261206/gdn_pro6000_4k/README.md)
