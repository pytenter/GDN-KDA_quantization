# GDN 草稿延伸分组 Split-KV 实测

同一张上海租机普通 RTX 4090、同一个 SGLang 0.5.19 引擎、TP1、batch 1。目标侧始终用 32 路分组 Split-KV、完整目标历史和长度为 16 的 FP32 ReplaySSM。草稿配置共用完整 BF16 KV、原生 MTP、四个验证位置及原写回路径。两条草稿延伸 CUDA Graph 分别使用原 Triton extend 和 32 路分组 Split-KV，后者的分片输出和归并均为 FP32。

## 结果

指标为三次中位数。吞吐增幅和节省时间先在各次同前缀试验内配对，再取中位数。草稿延伸 GPU 耗时覆盖该阶段整个调用，另列其中 CUDA Graph 的实测时长。

| 档位 | 原草稿延伸 GPU ms/轮 | 分组版 GPU ms/轮 | 省下 GPU ms/轮 | 原 Graph → 分组 Graph ms/轮 | 整轮 wall ms，原 → 分组 | 解码 tok/s，原 → 分组 | 配对吞吐增幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40K | 7.612 | 3.047 | **4.565** | 7.490 → 2.925 | 34.206 → 29.636 | 97.006 → 111.965 | **+15.421%** |
| 80K | 12.348 | 3.248 | **9.100** | 12.204 → 3.103 | 41.280 → 32.185 | 96.900 → 124.281 | **+28.271%** |

40K 三次配对的吞吐增幅为 15.389%–15.445%，80K 为 28.221%–28.311%。全轮 wall 延迟分别少了 4.570 和 9.098 ms/轮。每轮实际提交在两版间一致，40K 为 3.318，80K 为 4.000。六个正式配对的 256-token 输出逐 token 相同。

## 正确性和计时边界

- 用上轮 AIME26 第 30 题连续轨迹的真实 token 前缀重新 prefill。40K 和 80K 输入分别为 40,882 和 81,842 个 token，包含原始 178-token 题面。80K 前缀包含原轨迹首个 EOS，短窗沿用忽略 EOS 的固定长度贪心规则。
- 独立核对真实 Graph 的绑定张量。两种延伸路径均有四个因果查询，实际 MTP 层有 16 个 query head 和 4 个 KV head。历史索引与相应请求的页表一致，临时候选使用原目标验证分配的四个 KV 槽。目标侧用八个全注意力层的 32 路 Graph 保持完整历史。
- 40K 和 80K 分别核验了 12 和 11 个配对验证轮。接受长度、实际 token 提交及 ReplaySSM 环游标一致，覆盖首个草稿拒绝、部分接受、全接受和 checkpoint 合并。每档抽查的 5 轮完整目标 logits 及 24 层 checkpoint、卷积状态和有效环记录均逐位一致。四个草稿位置的 logits 最大相对 L2 差异在 40K 为 0.437%，80K 为 0.424%，实际用于下一轮的草稿 top-1 一致。
- 每个配置和前缀产生 256 token，三组重复交错执行。主吞吐剔除 prefill、开头 16 个 token、GPU 诊断轮和相邻保护轮。阶段 GPU 时间只取独立诊断轮。原始短窗每批都跑在相同物理 GPU 上，CPU 复算的四份导出与此次运行逐字节一致。

## 复现与原始数据

隔离目录在服务器的 `${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-split-20261212`。GPU 实际启动命令如下，复跑时用新的结果目录名。

```bash
cd ${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-split-20261212
MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU} \
  bash source/run.sh paired --repeats 3
```

原始完整 logits 和状态摘要张量保存在服务器的 `results/paired/qualification.pt`。 [部署与复算命令](../../deployment_variants/20261212/gdn_replay_draft_extend_split/README.md) · [逐请求计时](results/paired/timing.csv) · [配对汇总](results/paired/summary.json) · [逐轮计时](results/paired/timed-rounds.jsonl) · [正确性核验](results/paired/qualification.json) · 正式日志（仅原始运行目录） · SHA256 清单（仅原始运行目录）
