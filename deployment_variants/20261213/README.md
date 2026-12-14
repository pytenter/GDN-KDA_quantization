# GDN 早期决策实验的部署说明

[成本感知 MTP 扩展](gdn_mtp_cost_aware_extended/README.md)包含深度扫描、交叉回放、控制器代码和 12 月 14 日的阶段结果。

[结果与逐条复算](../../results/release-20261213.md)涵盖三轮研究和 12 月 12 日使用的长解码与固定深度基线。

- [状态特征实验](gdn_state_aware_mtp/README.md)使用固定深度扫描与同前缀回放的运行目录。
- [State Reader](gdn_query_state_reader/README.md)在归档题、扩展题和独立计时中分别使用 `collect.py`、`collect_expanded.py` 和 `collect_profile.py`。向独立运行目录复制本目录的 Reader 代码后，从同级 `gdn_mtp_early_decision` 补入 `attention.py`、`draft_grouped.py`、`features.py`、`plan.py`、`policies.py`、`prepare.py`、`runner.py` 和 `state_kernels.py`。这些文件与 Reader 运行副本的原始 SHA-256 一致。
- [早期信息和决策策略](gdn_mtp_early_decision/README.md)使用 16 槽 FP32 ReplaySSM。实际部署入口为 `online_early.py`。拟合与决策逻辑在 `policy_early.py`、`control_cuda.py` 和 `draft_segments.py`。深度探针采用修复后的 `deep_probe.py`。首轮失败状态见[快照](../../results/gdn_mtp_early_decision/snapshot.json)。修复不改变首轮在线计时入口。

## 环境与校验

GPU 运行采用独立目录、单张 RTX 4090、SGLang 0.5.19、PyTorch 2.9.1+cu128、Triton 3.5.1。Qwen3.5-9B 使用 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。SPEED-Bench v1.1 使用 `fa4e669bee2a4393c56aa8ed05a7c667897f9590`。冻结的输入仅以题号、长度和哈希发布。

在部署环境中设置以下变量。目录布局和先后顺序见每个实验的 README。

| 变量 | 用途 |
|---|---|
| `GDN_RUNS` | 实验根目录 |
| `GDN_BENCH_PYTHON` | 安装对应 GPU 依赖的 Python，默认使用 python3 |
| `CUDA_HOME` | CUDA 12.8 工具链目录 |
| `GDN_ANALYSIS_PATH` | 额外分析依赖的路径 |
| `SGLANG_PYTHON` | 上游 SGLang 的 python 源目录 |
| `GDN_ENDPOINT_PROTOCOL` | 已冻结的 AIME26 协议，仅长生成基线需要 |
| `MOTIVATION_GPU` | 当前分配设备的 GPU UUID |

[版本清单](../../results/release-20261213-sources.json)同时保存实验侧来源文件和公开副本的 SHA-256。启动脚本已将机器专用路径改为环境变量。运行收据中的哈希仍指向原始文件。新部署需在独立目录按各阶段的文件列表生成新的源码校验清单，并重新通过输入核验与正确性检查。保留原阶段退出检查，避免把资格失败或局部输出计入正式结果。
