# Qwen3.5-9B / 4B 窗口选深开发集试跑

[五法中文主表](GDN_Window_Pilot_Results/REPORT.md) · [逐次计时](GDN_Window_Pilot_Results/requests.csv) · [配对收益与区间](GDN_Window_Pilot_Results/comparisons.csv) · [选深与冷启动](GDN_Window_Pilot_Results/depth.csv) · [9B LaTeX](GDN_Window_Pilot_Results/9B.tex) · [4B LaTeX](GDN_Window_Pilot_Results/4B.tex)

每格先列 TAU40 的解码增益，再列含预填充的端到端增益。四项任务按几何平均等权，SPEED 的两个长度各占总权重的 1/8。

| 模型 | 相对 Best Fixed | 相对 OWO | 相对 UCBSpec |
|---|---:|---:|---:|
| 9B | +8.859% / +7.464% | +10.083% / +8.856% | +17.478% / +15.687% |
| 4B | +7.829% / +6.208% | +9.810% / +8.501% | +16.360% / +14.240% |

本轮 40 个已曝光开发样本包括 8 场 MT-Bench 双轮对话、GSM8K 和 HumanEval 各 8 题以及 SPEED 高熵 8K 与 32K 各 8 题。每个模型每法 48 条请求，最多输出 1,024 枚，自然 EOS。每题每法只计时一次，区间不能量化重复测速的波动。这次试跑不计入独立留出主表。

## 执行与核验

- 按最终分卡要求，仅在一张普通 RTX 4090 的 GPU 0 上先后运行 9B 和 4B。原题单组别保留为 `block`，仅用于分层，不能作跨卡复现。详见[设计](GDN_Window_Pilot_Results/design.json)、[实际队列](GDN_Window_Pilot_Results/jobs.csv)与[环境](GDN_Window_Pilot_Results/pilot_environment.json)。
- 初次资格检查遇到 GCC 9 缺少 C++20 头文件，随后在捕获投机图时显存不足。独立副本用 GCC 11 编译，仅预捕获 TAU40 可达的逐枚分段路径。原生固定图、目标验证和草稿延伸的 2 至 16 位置图均保留。新批次从资格阶段重新执行，未并入失败批次的计时。
- 120 条资格请求与预热单列。480 条有效计时包含 96 条新 AR，384 条投机均通过同卡逐 token 核验，含 80 条 MT 第二轮。实际交付 304,530 枚，核对 82,138 个投机轮次与 143,428 个流式包。原始文本与 token ID 留在私有环境。
- 每个任务只有 8 个样本。UCBSpec 先按 1 至 15 枚依次探索，9B 有 5/48 条、4B 有 2/48 条请求在进入后续决策前结束。建议在独立测量中单列冷启动与长输出，当前结果仅用于初筛。

## 复算

本目录收录脱敏包解压后的全部 20 个文件。原包 SHA-256 为 `d88406da23987bf5b79b2fb4fd8ca3bcb977905ce0b98e1dae0b92020ef59d45`。使用 Python 3.12 与 NumPy 1.26.4 验证。Linux 可以用 `sha256sum -c` 替代 `shasum -a 256 -c`。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
shasum -a 256 -c CHECKSUMS.sha256
(cd GDN_Window_Pilot_Results && shasum -a 256 -c CHECKSUMS.sha256 && python3 -B recompute.py)
```

[复算回执](verify.txt) · [时间和倍率](GDN_Window_Pilot_Results/rates.csv) · [相对固定深度](GDN_Window_Pilot_Results/vs_fixed.csv) · [综合倍率](GDN_Window_Pilot_Results/macro.csv)
