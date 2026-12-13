# GDN 长解码目标注意力选型与瓶颈诊断

上海租机 GPU 0 实测，普通 RTX 4090（SM89，24,564 MiB，450 W 功耗上限），SGLang 0.5.19、PyTorch 2.9.1+cu128、Triton 3.5.1、TP1、batch 1。Qwen3.5-9B 使用原生 MTP 完整草稿历史、FP32 ReplaySSM（环长 16）、BF16 attention KV、完整目标历史和因果遮罩。每请求实际验证 4 个位置，无 padding。GPU、权重、输入、采样与引擎参数见 [运行 manifest](results/winner/manifest.json) 和 [状态与 CUDA Graph 收据](results/winner/physical.json)。

## 表 1 · 目标验证 attention 选型

单层 GPU 毫秒，每档同一组 Q/K/V、物理页表和 4 个因果查询做 21 轮交错配对。分组配置计入历史扫描、归并和候选位置的注意力。

| 目标 attention 路径 | 10,240 附近 | 40,960 附近 | 81,920 附近 |
|---|---:|---:|---:|
| 原 Triton extend | 1.648 | 6.187 | 12.296 |
| 上游 FlashInfer FA2 默认切分 | 缺测 | 缺测 | 缺测 |
| 上游 FlashInfer FA2 固定 16 路 | 缺测 | 缺测 | 缺测 |
| 分组 Split-KV 2 路 | 0.362 | 1.347 | 2.649 |
| 分组 Split-KV 4 路 | 0.197 | 0.713 | 1.372 |
| 分组 Split-KV 8 路 | 0.120 | 0.408 | 0.754 |
| 分组 Split-KV 16 路 | 0.090 | 0.282 | 0.492 |
| **分组 Split-KV 32 路** | **0.086** | **0.254** | **0.433** |

三份输入取自同一条连续生成轨迹的第 3 层（从 0 计），各有 10,293、41,014、81,974 个历史位置，再加四个按位置因果可见的后缀。六条成功路径都通过 FP64 因果参考检查和末候选扰动检查。分组路径的分片结果和归并均为 FP32，最终输出为模型的 BF16。40K 和 80K 等权选型，32 路相对 16 路的配对加速中位数是 **1.109×** 和 **1.135×**。两点综合延迟差超过预设的 3% 加赛阈值，三个实测长度均由 32 路胜出。[逐次 timing CSV](results/selection/timing.csv) · [选型依据](decision.json) · [输入与页表收据](results/capture/snapshots.json)

上游对照缺测。实装 FlashInfer 0.6.7.post3 的 CUDA FA2 在 BF16 Q/K/V、FP32 分片与归并的组合下编译失败，NVCC 指向 `cp_async.cuh:175` 的向量宽度检查。实装的 SGLang 原生 Split-KV 验证入口限定 gfx95，FlashAttention 4 的 SM8x 分支也不支持此处的 paged Split-KV。相对上游的加速比缺少同精度实测。编译失败和源码收据（仅原始运行目录） · [精度与遮罩核验](results/selection/selection.json)

## 表 2 · 32 路连续长 decode

用原始 AIME26 第 30 题的 178 个输入 token 起跑，贪心并忽略 EOS，实际连续提交 **81,920** 个输出 token。21,548 个实际提交轮均走 CUDA Graph，目标验证每轮四位置。目标分片实测 launch grid 为 `[1,4,32]`，每个诊断轮的 8 个全注意力层都出现了扫描和归并。首次 EOS 在第 60,062 个输出 token，80K 指标来自这一固定长度压力测试的 EOS 后续生成。与用于采集的 16 路轨迹首次分叉在第 956 个输出 token，16 路和 32 路的 token ID 分别为 38406 和 1698。[完成收据](results/winner/complete.json) · [目标路径收据](results/winner/target-path.json) · [输出 token 与哈希](results/winner/requests.json)

GPU 行每格依次为 **ms/轮 / ms/实际提交 token**。wall 行使用未开启 profiling 的完整轮，阶段行使用独立的 CUDA event 和 Nsight 窗口。

| 指标 | 10,240 | 40,960 | 81,920 |
|---|---:|---:|---:|
| 目标验证可见的最大上下文范围（token） | 8,376–10,414 | 39,095–41,134 | 80,056–82,096 |
| 正式计时轮数 / 提交 token | 472 / 1,827 | 510 / 1,831 | 457 / 1,828 |
| 独立诊断轮数 / 提交 token | 41 / 160 | 40 / 158 | 40 / 160 |
| **纯解码 tok/s** | **134.782** | **105.465** | **97.185** |
| 整轮 wall ms | 28.719 | 34.041 | 41.158 |
| 提交 token/轮 | 3.871 | 3.590 | 4.000 |
| wall ms/提交 token | 7.419 | 9.482 | 10.290 |
| 草稿合计 | 9.498 / 2.434 | 13.735 / 3.477 | 19.396 / 4.849 |
| └ 提议阶段 attention | 0.149 / 0.038 | 0.749 / 0.190 | 1.574 / 0.394 |
| └ 提交后草稿延伸 | 3.924 / 1.005 | 7.494 / 1.897 | 12.254 / 3.063 |
| 　 └ 草稿延伸中的全历史 attention | 1.090 / 0.279 | 4.645 / 1.176 | 9.382 / 2.346 |
| **目标 verify** | **19.166 / 4.911** | **20.234 / 5.122** | **21.671 / 5.418** |
| └ 全注意力合计 | 0.448 / 0.115 | 1.527 / 0.387 | 2.959 / 0.740 |
| 　 └ 分片扫描 | 0.386 / 0.099 | 1.463 / 0.370 | 2.895 / 0.724 |
| 　 └ 归并与候选位置注意力 | 0.061 / 0.016 | 0.064 / 0.016 | 0.064 / 0.016 |
| └ GDN 与 checkpoint 合并 | 0.414 / 0.106 | 0.416 / 0.105 | 0.418 / 0.104 |
| └ 其他前向 kernel | 18.277 / 4.683 | 18.265 / 4.624 | 18.268 / 4.567 |
| 接受判定 | 0.025 / 0.006 | 0.025 / 0.006 | 0.025 / 0.006 |
| 状态提交 | 0.033 / 0.009 | 0.033 / 0.008 | 0.033 / 0.008 |

80K 时，**目标 verify 的绝对耗时最高**，为 21.671 ms/轮。40K 到 80K，最大的增量在草稿，增加 **5.661 ms/轮**。其中，提交后为下一轮更新草稿缓存的全历史 Triton attention 从 4.645 增至 9.382 ms/轮，增加 **4.737 ms/轮**。目标 verify 增加 1.437 ms/轮，主要来自历史分片扫描多花 1.432 ms/轮。归并和 GDN 状态合并的耗时基本持平。

吞吐从 **105.465 降到 97.185 tok/s，下降 7.851%**。整轮 wall 延迟增加 20.907%，每轮实际提交反而从 3.590 增至 4.000 个 token，多提交抵消了一部分单轮变慢的影响。每提交一个 token 的 wall 耗时增加 0.808 ms。

在每个里程碑前约 2,048 个输出 token 中，取中心附近约 160 个 token 单独跟踪，正式吞吐剔除这些轮、六轮保护带和最后被输出上限裁短的轮。GPU 摊销分母是相应诊断轮的实际提交数。逐轮进度用 scheduler 的提交收据，避免依赖流式包的到达间隔。时间线显示外层阶段无 GPU 区间重叠。目标前向 event 与 kernel 时间并集之间有约 0.026 ms/轮间隙，GPU 分项与 wall 吞吐各用自己的取样轮。[逐轮正式计时](clean-rounds.jsonl) · [逐轮 GPU 诊断](profile-rounds.jsonl) · [汇总 CSV](long-timing.csv)

## 复跑与核验

复跑按 [部署说明与命令](../../deployment_variants/20261212/gdn_replay_kv_tune/README.md) 创建独立目录。实测目录是服务器上的 `${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-kv-tune-20261212`。该目录的 `results/capture/point-*.pt` 保留原始 Q/K/V，`results/winner-nodes.*.nsys-rep` 和对应 SQLite 是三段 GPU 时间线。本地保留了时间线、逐轮记录、配置、编译日志和数据校验清单。[复算脚本](../../deployment_variants/20261212/gdn_replay_kv_tune/reduce_long.py) · SHA256 清单（仅原始运行目录） · 长跑日志（仅原始运行目录）

在实测目录直接复算已有收据的命令

```bash
cd ${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-kv-tune-20261212
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/source" \
  "${GDN_BENCH_PYTHON:-python3}" -B \
  analysis/reduce_long.py "$PWD" grouped-32
```

CPU 已用三份 SQLite 和逐轮原始记录复算。四份汇总与逐轮输出在本地与服务器上逐字节一致。
