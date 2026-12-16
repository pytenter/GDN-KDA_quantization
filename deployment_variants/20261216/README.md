# Qwen3.5-9B 原生 MTP 的停止决策与隐藏状态探测

这三项研究从 [Utility-v3](gdn_mtp_utility_v3/final/README.md) 的停止位置出发，使用同一已提交前缀比较不同决策。原生 MTP 和目标模型权重保持冻结。仓库提供实验代码、协议和核验方法。原始题目、逐 token 记录、模型、隐藏向量、拟合参数、计时文件及独立复算包单独保管。

| 实验 | 研究问题 | 运行入口 | 输入 |
|---|---|---|---|
| [Oracle 与 LOCK 消融](gdn_mtp_oracle_lock/README.md) | 区分过早停止、锁定与判断成本 | `gdn_mtp_oracle_lock/run.sh` | V3、V4 原档和对应的实测时钟 |
| [Stop-Value](gdn_mtp_stop_value/REPRODUCE.md) | 停止时额外提出 0、1、2、4 枚草稿的预期收益 | `gdn_mtp_stop_value/run.sh` | 严格配对面板、各折模型和参考收据 |
| [Hidden State Probe](gdn_mtp_hidden_probe/REPRODUCE.md) | 目标与 MTP 的隐藏向量能否帮助判断追加机会 | `gdn_mtp_hidden_probe/analysis.sh` | 已冻结的停止记录、BF16 表示和独立 GPU 成本收据 |

## 检查公开源码

在仓库根目录执行下面的命令即可核对文件摘要、Python 语法、Shell 语法和协议 JSON。此步骤仅需 Python 3.12 和 Bash，不需要 GPU 或私有输入。清单只覆盖以上三个目录。

```bash
python3 -B deployment_variants/20261216/verify_sources.py
```

## 用已保存的归档复算

各项目说明中提到的压缩包和 `run/` 输入需要另外准备。仅克隆本仓库可以检查源码，无法还原历史 GPU 测量。Oracle 与 Stop-Value 的复算路径见上表。以下命令以已解压的 Hidden State Probe 输入为例。

```bash
set -eu
code="$PWD/deployment_variants/20261216/gdn_mtp_hidden_probe"
: "${HP_INPUT:?Set HP_INPUT to the absolute path of the extracted input directory}"
export HP_INPUT
test -s "$HP_INPUT/freeze.json"
scratch="$(mktemp -d)"
python3.12 -m venv "$scratch/env"
"$scratch/env/bin/python" -m pip install -r "$code/requirements.txt"
export PYTHON="$scratch/env/bin/python"
export HP_RUN="$scratch/work" HP_OUT="$scratch/results"
bash "$code/analysis.sh" all
echo "$HP_OUT/REPORT.html"
```

`analysis.sh` 按顺序执行 `pilot`、`stats` 和 `finish`，只使用 CPU。按题分折，三次时钟轮流留出。吞吐来自同前缀策略回放。单独的 GPU 控制器开关实验估计增量成本，保持验收逻辑不变。报告脚本中的研究文字针对该次冻结数据，换数据后应重新核对正文与表格。

## 在原有环境复查 GPU 采集

仅针对已有 Utility-v3 运行目录、原始轨迹、对应 SGLang 运行时和专用 RTX 4090 的情况。完整步骤见 [Hidden State Probe 复现说明](gdn_mtp_hidden_probe/REPRODUCE.md)。TP1、batch 1，FP32 ReplaySSM 使用 32 槽，目标验证和草稿延伸均为 32 路分组 Split-KV，保留完整历史。

- 将 `V3_ROOT` 指向原始部署，`INPUT` 指向解压的输入目录，`DEST` 设为全新目录。脚本从原始前缀记录重建历史快照摘要，无需公开样本清单。
- 设置 `GDN_BENCH_PYTHON`、`CUDA_HOME` 和可选的 `GDN_ANALYSIS_PATH`。将 `HP_GPU_UUID` 设为分配的 GPU 0 的完整 UUID。启动器核对硬件表和实际设备。CPU 复核从归档的 `logs/qa.hw` 读取同一标识，还原公开协议里 `{GPU_UUID}` 的原值并核验冻结摘要。
- `gpu/reproduce.sh` 执行采集前后的配对检查及采集。CPU 生成参数之后再执行 `gpu/cost.sh`。两种路径分开计时。公开版沿用冻结的采集、验证和开关计时代码。
