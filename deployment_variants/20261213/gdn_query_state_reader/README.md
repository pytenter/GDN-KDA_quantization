# GDN 已提交状态与原生 MTP 追加接受预测

本轮在上海租机单张 RTX 4090 上进行。冻结 Qwen3.5-9B、原生 MTP、BF16 KV、FP32 递推 ReplaySSM（16 槽），目标验证和草稿延伸均采用全历史 32 路分组 Split-KV。SPEED-Bench v1.1 使用原模型 greedy 规则和自然 EOS，最多 4096 个新增 token，TP1、batch 1。显卡、实际命令和版本见逐阶段 `manifest.json`、`physical.json`、`target-path.json` 和 `graphs.json`。

## 输入与续跑

1. 归档来源为 `run/gdn_state_aware_mtp_20261213` 和 `run/gdn_mtp_depth_scan_20261212`。复用已验证的 15 个 k/重复分支记录，保留原 40 道题及 2516 个已选前缀。用原候选和原已提交 token 教师强制回放补采状态。旧复核题沿用历史身份。
2. `freeze.py` 在冻结 revision 上选新题，使用真正的模板编码、原模型上下文容量和与旧题交叉去重。保存 `original-plan.json`、`added-{development,test}.json`、`added-inputs.json`、`splits.json`、`basis.npz`。各输入档 64 道开发题、4 道历史复核、16 道全新独立题。
3. 实测目录载有按阶段解析的 `source/`、归档源 SHA 和 GPU 环境。复跑需接好经验证的 SGLang 环境、权重软链接及旧运行目录，按原 checkpoint revision。使用单一 GPU UUID 启动。运行器逐题写完整收据并在两端校验，阶段退出和 `complete.json` 同时成功后记账。
4. `source/collect.py` 采旧题；`source/collect_expanded.py` 固定新题版扩展。两者均保留在运行目录的源码快照中。新题在因果位置采样，从同一已提交状态对每个深度真运行三遍。额外单独采集 SVIP 的熵序列。

```bash
# 建立与实际部署相同的四个挂接点。将变量指向保留的已验证目录。
ln -s "$prior_state_aware_run" archive
ln -s "$gdn_long_decode_run/models" models
ln -s "$gdn_long_decode_run/runtime" runtime
ln -s "$gdn_split_kv_run/inputs" inputs

# 在已绑定模型、原回放、环境和冻结输入的实验工作目录内
export MOTIVATION_GPU="${MOTIVATION_GPU:?Allocated GPU UUID}"
bash source/collect_reader.sh qual archived development

# 折外训练和最终模型，使用同步后的运行文件
export PYTHONPATH="$reader_source:$repo/deployment_variants/20261213/gdn_state_aware_mtp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
"$analysis_python" "$reader_source/train_reader.py" fit "$run" "$previous" --epochs 24
"$analysis_python" "$reader_source/decision.py" forecast "$run" "$previous"

# GPU 端独立物理槽采集和量测。部署时使用 GPU 运行目录的固定源码。
bash source/profile_reader.sh
bash source/measure_gpu_cost.sh

# 把 gpu-cost.json 同步回 CPU 运行目录后，冻结策略并验证冻结文件的 SHA。
"$analysis_python" "$reader_source/decision.py" freeze "$run" "$previous"

# 仅在 GPU 端收到并校验冻结收据后启动独立测试
bash source/test_reader.sh

# 独立评估、实际计时复算和报告
"$analysis_python" "$reader_source/train_reader.py" evaluate "$run" "$previous"
"$analysis_python" "$reader_source/decision.py" evaluate "$run" "$previous"
"$analysis_python" "$reader_source/decision.py" audit-development "$run" "$previous"
"$analysis_python" "$reader_source/decision.py" audit-test "$run" "$previous"
"$analysis_python" "$reader_source/measure.py" "$run" "$previous"
"$analysis_python" "$reader_source/publish_summary.py" "$run"
"$analysis_python" "$reader_source/seal_results.py" "$run" "$previous"
```

分析环境使用 PyTorch 2.9.1、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2、Matplotlib 3.10.6、tokenizers 0.23.3。实际 GPU 依赖取 `manifest.json`。预测器训练的三个种子为 446、953、2145；吞吐策略固定 446。每个归档或新题的输入、输出、特征、历史、真 GPU 分支计时都由对应收据引用，也能单独复算。

## 统计与成本

- `reader_data.py` 核对标签的嵌套、重复一致、目标参考、单调和 EOS/长度边界。被排除的行和所有真实原始计时均保留。
- `train_reader.py` 用按题分组的四折开发集选择架构、查询 Rank、归一化和读取布局。每折拟合自己的 PCA、尺度和确切 layer/head 下标。开发折是选择依据，最终因果对照使用独立测试。
- `state_read.py` 从精确的逻辑状态取低秩投影，实际 query 与历史状态在当前验证前对齐。一个物理 head 的 checkpoint 为 65536 字节，与读出 rank 无关。
- `decision.py` 对每题前缀用训练部分拟合成本，分母始终为实测总墙钟。扣除真实预测与同步开销；继续草稿分段图的附加成本在级联在线通过前无法从静态分支重放中取得。表中单独标注实测范围。
- `measure.py` 输出标签生存率、条件观测掩码、校准、逐前缀预测、按题配对区间、高置信度和匹配统计。最终报告及六张 PNG/PDF 图由 `publish_summary.py` 复算。
