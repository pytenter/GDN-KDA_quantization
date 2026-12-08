# Ling 首阶段 MLA 读取与 batch 64 分项计时

使用原 PRO 6000 上的冻结部署和同一批 4K／8K 输入。B 保留原生全历史草稿。F 沿用 2,048 历史位置、分组三段草稿 CUDA Graph 和单次扫描的目标引导刷新。三组都走完整目标历史、四位置验证和作者 LeapQuant rank-4 INT8 W16。

`profile_case.py` 在实际执行流放置 CUDA event。F 的索引生成与注意力起止事件跟随已捕获的草稿 Graph 回放。B 对原生草稿 Triton MLA 和打包页表展开各自计时。刷新范围包含已接受长度、目标 query 准备和排名，另存每次排名区间。记录结束时同步，形状与实际因果读取审计单列在第 1、32、64 轮。分项汇总排除这三轮。重叠的区间按各自定义报告，例如索引 kernel 计入草稿前向，排名属于刷新区间。

`sampled_stage0.py` 只在 Ling 的同形四位置草稿阶段读取每请求一个真实采样行的 2K 历史。沿用分组注意力 kernel、相同 split 规则和原采样行位置。MLA 投影和 KV 写入继续处理原打包行。原生 proposer 在这层之后只取采样行作为下一枚草稿的 logits 和 hidden。输出重新放回原打包位置，使其他模型算子继续使用相同形状。

`prototype_case.py` 独立检查同一实测 Q/K/V 下采样行的注意力输出与 LSE，并对同一份模型输入复跑全打包前向，逐位比较采样 logits 和 KV 写槽。4K/8K 均检查 batch 2 和 batch 64。正式比较使用关闭事件、影子计算和同步探针的 64 轮纯解码。

## 复现

在原 PRO 6000 上使用上一轮的 `source` 快照。实验每个阶段独占该 GPU 的实验锁，保留独立运行目录。

```bash
out=run/pro6000_kda_stage0_profile_20261207
prior=run/pro6000_batch64_20261207
prev=run/pro6000_kda_f_optimized_20261207/source
mkdir -p "$out/source"
cp -a "$prev/"{pro6000_batch64,pro6000_vllm_lq,pro6000_vllm_lq_fast_f,pro6000_kda_f_optimized} "$out/source/"
cp -a deployment_variants/20261207/pro6000_kda_stage0_profile "$out/source/"
task="$out/source/pro6000_kda_stage0_profile"
bash "$task/launch.sh" "$out" profiles
bash "$task/launch.sh" "$out" prototype
```

使用两条命令各自打印的证据目录。`profiles` 保存 B/F 分项运行，`prototype` 保存状态核验和采样行分项运行。正式阶段验证这轮的真实状态收据，按每个长度三次交错执行完整草稿、原 F 和采样行 F。

```bash
profiles="$out/profiles/本次目录"
prototype="$out/prototype/本次目录"
python3 -B "$task/summarize_profile.py" --baseline "$profiles" --prototype "$prototype" --out "$out/breakdown.json"
bash "$task/launch.sh" "$out" formal --prior "$prior" --proof "$prototype"
python3 -B "$task/suite.py" "$out/formal" --report
```

每条正式结果写入独立收据。恢复时重新校验已有正确行，计时和分项在各自目录中保存。
