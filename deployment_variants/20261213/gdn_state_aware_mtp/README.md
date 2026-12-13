# Qwen3.5-9B 递归状态感知 MTP 动机实验

实验使用上海租机 GPU 0 的普通 RTX 4090，TP1、batch 1、BF16 KV、FP32 ReplaySSM 及 16 槽环。目标验证和草稿延伸均使用 32 路全历史分组 Split-KV。五档真实验证宽度为 4 至 8。SPEED-Bench v1.1 使用 revision `fa4e669bee2a4393c56aa8ed05a7c667897f9590`。所有请求关闭思考，greedy，最多生成 4,096 token，按自然 EOS 停止。

## 数据和量化口径

- `original` 复跑原 32 条提示上的 288 个真实轮次边界。每个边界三次交错计时，逐候选核对每次提议、提交、接受数和统一参考输出，保留与原归档的匹配计数。
- `discover` 对此前未使用的提示按冻结 ID 和文本去重后建立独立轨迹，8K 和 32K 各 4 道。所有参考生成均按 k=3 连续运行。
- `dense` 保留原样本，从自然轮次中增加到每题最多 64 个内部前缀。尾部近 EOS 或接近输出上限的样本在原始表独立标识。原题用于分组交叉验证，新增题只评估预先冻结的模型或策略。
- 每个前缀先快照目标 FP32 checkpoint、卷积状态、ReplaySSM 环和游标、草稿和目标的 KV 历史索引及后缀槽。深度分支从同一份快照独立执行，计时排除恢复。正式使用五种真实 CUDA Graph 形状，统一参考由独立的 k=7 强制候选分支给出。分别保留实际与统一参考提交。
- Y4～Y7 用统一目标判定下相邻深度实际多提交一个 token 定义。只有三次重复一致且候选可嵌套的内部前缀用于这个边际标签。稳定性、EOS 附近、实际与参考输出差异保存在分支原始收据。P(A≥j) 和条件接受率由统一验证的首拒位置单独计算。

## 信号何时可用

| 信号 | 时间点与取法 |
| --- | --- |
| 上下文、重复、历史反馈、ReplaySSM 游标 | 起草前已知。接受历史来自同一请求此前所有已经运行的 k=3 轮。首次拒绝计为已测试，拒绝后和未提议的位置分别记账。 |
| 草稿首枚分布 | 此实现上轮延伸已经生成下一轮的首枚提议。分布统计另外计算并实测代价。严格无 MTP 的轮前探针单列。 |
| 草稿熵、置信度及 margin | 续猜第 j 枚时只使用已产生的 1…j−1 行 logits。完整词表熵和 top-8 重归一化近似分开记录。 |
| 目标隐藏与 logits | 来自上轮最后一个真正经过目标前向、已被接受并提交的位置。接受后的目标补发 token 若尚未经过目标前向，留到下一轮。采集最后六层统计及末层全维向量。 |
| E1 逻辑状态及残差 | 读取已接受的 ReplaySSM 环记录，从存储的 FP32 checkpoint 重放。统计每层每 V head 的状态范数、更新及相对更新量、cosine、delta-rule 残差和 rank-one 范数。记录过去 4、8、16 个已处理的位置。用于离线信息上限。 |
| E2 门控及环记录 | 复用已提交记录中的 decay、beta、K 和 BF16 更新向量。记录实际 Q/K/V 及变化。更新向量导出的残差是近似值。 |
| E3 四层环统计 | 对预先指定的第 1、8、15、22 个紧凑 GDN 层运行读环统计核。代价评估使用每个信号在层和 head 上的六个均值，计入聚合与主机读取。各层分开的均值、标准差和最大值额外分析。该实现采用独立 kernel，代表可融合候选。 |
| 全注意力对照 | 同一已提交行的 Q/K/V/O 范数及相邻已处理行的输出变化。最后全注意力层记录 32 个 split 的 FP32 log-sum-exp 汇总得出的历史集中度。 |

状态布局为 `[layer, slot, V head, V, K]`，32 个 V head 分组共享 16 个 K head。
已处理 token 的乘性衰减为 `a = exp(g)`。令 `k̂ = k / sqrt(sum(k²) + 1e-6)`，
则残差为 `R = v − a·S_prev·k̂`，更新为 `S = a·S_prev + β·R·k̂ᵀ`。
门控采用 `g = −exp(A_log)·softplus(a_proj + dt_bias)` 和 `β = sigmoid(b_proj)`。
实际实现见 SGLang 的 `sglang/srt/layers/attention/linear/gdn_backend.py` 和
`sglang/kernels/ops/attention/fla/gdn_replayssm_spec_decode.py`。
按真正接受的长度裁剪环的逻辑前缀。资格阶段用独立 Torch 递推核对两端层与头的特征。

## 统计和计时

训练、缩放、PCA、正则回归、阈值、选层和选 head 以提示为单位隔离。Bootstrap 也整题重采样。完整隐藏向量线性探针与折内 32 维 PCA 分开。三次计时平均进入同一个前缀的成本，语义标签只计一次。Oracle 使用整批提交量除以整批时延，另外用两个重复选档、第三个重复估计速度波动。所有诊断选择器留在 GPU 实验之外。

连续运行独立保存正式流式时间和 GPU 分项诊断。正式吞吐以首包后实际输出量除以首包后墙钟时间。Hibana 按真实上轮接受结果更新 EMA。SVIP 使用实际 proposal logits 每次决定是否继续，提案部分逐步 eager，目标验证和提交后延伸继续使用各自真实宽度的 CUDA Graph。用逐轮真实宽度计算提出草稿数，避免引擎元数据用启动深度估算动态请求的提出总量。论文规则和迁移细节见 [RELATED_WORK.md](RELATED_WORK.md)。

## 复跑

以下命令使用已有权重、运行时和冻结数据。用新目录保护既有收据。上述 GPU 编号及 UUID 对应原运行机器。

```bash
depth=${GDN_RUNS:?Set GDN_RUNS}/gdn-mtp-depth-scan-20261212
previous=${GDN_RUNS:?Set GDN_RUNS}/gdn-mtp-paired-replay-20261212
data=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-long-decode-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-state-aware-mtp-reproduction
src=/path/to/GDN-KDA_quantization/deployment_variants/20261213/gdn_state_aware_mtp
python="${GDN_BENCH_PYTHON:-python3}"
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$root"/{source,cache,logs,ops,results}
cd "$root"
for name in models inputs runtime; do ln -s "$depth/$name" "$name"; done
ln -s "$previous" previous
cp "$depth"/source/{runner.py,attention.py,launch.sh} source/
cp "$src"/{collect_all.sh,draft_grouped.py,entry.py,features.py,paired.py,plan.py,prepare.py,run.sh,state_kernels.py} source/
sha256sum -c "$depth/ops/frozen-inputs.sha256" "$depth/ops/runtime-sources.sha256"
"$python" -B source/plan.py "$root" --previous "$previous" --data-root "$data"
sha256sum source/* plan-original.json plan-discover.json holdout-inputs.json > ops/collect-source.sha256
bash source/run.sh qual
bash source/collect_all.sh "$depth"

mkdir -p online-job/{source,cache,logs,ops,results}
cd online-job
for name in models inputs runtime plan-original.json; do ln -s "../$name" "$name"; done
cp ../source/{runner.py,attention.py,launch.sh} source/
cp "$src"/{bench_online.sh,calibrate_online.py,dataset.py,draft_grouped.py,entry.py,features.py,online.py,paired.py,plan.py,policies.py,prepare.py,state_kernels.py} source/
sha256sum source/* plan-original.json > ops/online-source.sha256
"$python" -B source/calibrate_online.py "$root" ops/calibration.json
bash source/bench_online.sh ops/calibration.json
```

原始收据与 `plan-*.json` 下载或直接在实验机留档后，在 CPU 上复算。

```bash
repo=/path/to/GDN-KDA_quantization
run=$repo/run/gdn_state_aware_mtp_20261213
src=$repo/deployment_variants/20261213/gdn_state_aware_mtp
cd "$run"
uv venv --python 3.12 .analysis-env
uv pip install --python .analysis-env/bin/python numpy==1.26.4 scipy==1.15.3 scikit-learn==1.7.2 matplotlib==3.10.6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.analysis-env/bin/python
"$py" -B "$src/analyze.py" "$run" --phase original
"$py" -B "$src/analyze.py" "$run" --phase dense
"$py" -B "$src/focused_state.py" "$run"
"$py" -B "$src/online_stats.py" "$run/online-job" "$run/analysis-online"
"$py" -B "$src/figures.py" "$run"
"$py" -B "$src/report.py" "$run"
"$py" -B "$src/seal.py" "$run" "$src" "$repo"
```

实验运行目录中的 `plan-*.json`、`results` 和 `ops` 提供输入身份、逐前缀/逐请求结果、模型及运行时版本、退出状态和源码哈希。归档中保留旧实验报告及重试证据。批次级或端到端比较的口径与离线前缀回放分别标注。
