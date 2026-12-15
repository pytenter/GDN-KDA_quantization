# Qwen3.5-9B 成本感知 MTP 的深度扩展和交叉回放

[12 月 15 日双卡执行和复算](dual/README.md)使用本目录的模型、扫描和控制器，在新题单上完成 9,408 条独立请求。

[12 月 14 日结果与覆盖范围](../../../results/gdn_mtp_cost_aware_extended/README.md) · [既有在线基线](../gdn_mtp_early_decision/README.md) · [方法对照](RELATED_WORK.md)

## 代码与数据

以提交 `247a068d2ea84480819d23a1b1085146c9c9867d` 为基线。[sources.json](sources.json) 逐文件记录实际运行副本和发布副本的 SHA-256。相同内容直接引用已有目录。发布版将特定设备、路径和文件锁改由环境变量指定。位置与标签含义如下。

| 路径 | 功能 |
|---|---|
| [source/deep_probe.py](source/deep_probe.py) 与 [source/paired_deep.py](source/paired_deep.py) | 重建归档前缀，在相同起始状态下交错测量实际宽度 k+1，每个深度三次 |
| [source/check_stage.py](source/check_stage.py) 与 [next/audit_extended.py](next/audit_extended.py) | 检查设备、状态、图宽度、逐题哈希和完成记录 |
| [next/scan_analysis.py](next/scan_analysis.py) | 固定深度、边际接受、分项耗时和两种事后选择上限 |
| [next/cross_run.py](next/cross_run.py) 与 [next/cross_prefix.py](next/cross_prefix.py) | 在四种轨迹来源上保存并恢复同一位置，分别运行 13 种方法 |
| [offline](offline/) 与 [next/sensitivity.py](next/sensitivity.py) | 原控制器复核、组件消融、模拟检查价格 |
| [next/utility_models.py](next/utility_models.py) 与 [next/fit_extended.py](next/fit_extended.py) | 继续观察的价值、候选模型、按提示分折验证 |
| [next/online_extended.py](next/online_extended.py) 与 [next/pipeline.sh](next/pipeline.sh) | 扩展控制器校准、资格核验和后续队列，完成范围以结果清单为准 |

V1 的线上 `utility` 使用原控制器，上限为 7。扩展版保留该算法作为重新拟合的对照，V2 在开发集内比较继续价值估计、成本建模和回归器等候选，分别为上限 7 和 15 选型。正动作指定最终深度，负动作指定下一次观察前再生成几枚。诊断中的临时模型只用于校准。[双卡正式在线结果及配对统计](../../../results/gdn_mtp_cost_aware_extended/final_20261215/README.md)已于 12 月 15 日补齐。

## 公开数据复算

从仓库根目录执行。第一条只需要 Python 3.10 或更高版本。第二条在空目录中校验并组装 63 个运行文件，额外复制一份供后处理导入的 `v1_ablation.py` 和前缀清单。绘图需要 NumPy 和 Matplotlib，写入单独的临时目录。

```bash
REPORT="$PWD/results/gdn_mtp_cost_aware_extended"
SRC="$PWD/deployment_variants/20261213/gdn_mtp_cost_aware_extended"
python3 "$REPORT/verify.py"
RUN="$(mktemp -d)"
python3 "$SRC/assemble.py" "$RUN"
export PYTHONPATH="$RUN/next:$RUN/source:$RUN/offline"
PLOTS="$(mktemp -d)"
for dir in analysis v1 sensitivity; do ln -s "$REPORT/$dir" "$PLOTS/$dir"; done
MPLBACKEND=Agg python3 -B "$RUN/next/research_figures.py" "$PLOTS"
ls "$PLOTS/figures"
```

## 具备原始归档时复跑 GPU

以下命令需要 Linux、普通 RTX 4090、原 SGLang 0.5.19 ReplaySSM 环境与 PyTorch 2.9.1+cu128。使用 Qwen/Qwen3.5-9B 的 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 和原生 MTP。沿用上节刚组装的空白实验目录。原始归档、题面、输入 token、逐轮状态、环境与权重需由运行者提供，公开 CSV 支持统计复核。禁止在已有任务的目录上重新组装。

将 `EARLY_RUN` 指向保留原始题单、输入、预热题、Parquet 源文件、模型、SGLang overlay、控制器与逐题原始记录的上一轮在线目录。保留其 `previous` 指向的 Reader 归档，以及同级的 `gdn_query_state_reader_20261213T0556Z`、`gdn_state_aware_mtp_20261213`。模型和环境也可以直接链接到同版本独立目录。使用包含 PyTorch、NumPy、SciPy、scikit-learn、PyArrow、Transformers 和 Matplotlib 的 Python。

```bash
export EARLY_RUN="${EARLY_RUN:?absolute path to the early-decision archive}"
export EXT_GPU_UUID="${EXT_GPU_UUID:?allocated GPU UUID}"
export GDN_BENCH_PYTHON="${GDN_BENCH_PYTHON:?absolute path to python}"
cd "$RUN"
ln -s "$EARLY_RUN" base
for f in previous inputs revisit.json input-tokens.json models runtime; do
  test -e "$EARLY_RUN/$f" && ln -s "$EARLY_RUN/$f" "$f"
done
export MOTIVATION_GPU="$EXT_GPU_UUID"
source source/env_gpu.sh
export PYTHONPATH="$RUN/next:$RUN/source:$RUN/offline:$PYTHONPATH"
"$python" -B source/freeze_inputs.py . "$EARLY_RUN"
bash source/run_extended.sh smoke-32 smoke-16
bash source/queue_after.sh
"$python" -B next/scan_analysis.py .
```

旧版消融需要原来的拟合参数和独立前缀。以下步骤读取原归档，只写入新目录。

```bash
for stage in reproduce diagnose_v1 v1_ablation; do
  CUDA_VISIBLE_DEVICES="" "$python" -B "offline/$stage.py" "$EARLY_RUN" .
done
CUDA_VISIBLE_DEVICES="" "$python" -B next/sensitivity.py . "$EARLY_RUN" historical
```

[队列](next/pipeline.sh)先做两档校准和来源交叉回放，等原来 12 个在线阶段全部核验后才启动扩展组。需要 `base/decision.json` 与原在线控制器一致。仅想复算已有收据时跳过队列和后处理，使用下方只读输入命令。

```bash
bash next/pipeline.sh && bash next/postprocess.sh
```

有完整的扫描和交叉回放原始记录时，可以单独重建汇总。命令会刷新当前实验目录中的分析表，需在副本上运行。旧在线队列未齐时生成带 `partial-` 前缀的表。

```bash
"$python" -B next/prior.py base .
"$python" -B next/audit_extended.py original . base
"$python" -B next/scan_analysis.py .
"$python" -B next/cross_report.py .
"$python" -B next/research_figures.py .
```
