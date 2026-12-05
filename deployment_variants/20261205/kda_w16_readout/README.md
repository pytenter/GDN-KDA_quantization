# Ling KDA W16 直接读出实验

A `native_fp32` 使用 SGLang 的 Triton batch-one KDA。B `lq_dense_w16` 使用上一轮实际部署的物理 INT8 LeapQuant。C `lq_readout_w16` 使用同一 checkpoint、FP32 窗口记录与原 KDA 门控。第 1–15 步共享读取 INT8 矩阵以计算两个投影，两侧 scale、rank-4 分量和真实窗口记录分别贡献到投影。第 16 步调用基线的 `_step` 完成合并与写回。

直接读出沿用 [LeapQuant 附录 B.2/B.3](https://arxiv.org/html/2609.38166#A2.SS2) 的窗口展开和分解，累积衰减在 SM89 Triton 中通过反向扫描得到。[官方普通步内核](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L966-L1069)

## 输入与实际运行副本

单层读取先前原生 GPU KDA 在 AIME26 第 30 题 seed 1 真机采集的 FP32 prefill 末态、256 步输入投影和门控。整模型复用同一题的 4,096 / 40,960 个已归档生成 token 作为历史，跟随 32 个预热、256 个实际计时 decode 步。两个窗口都早于首次 EOS。普通 decode 使用相同 SGLang 配置和 CUDA Graph。模型层仍执行原来的采样前向，runner 随后塞入同一个固定 token。

`prepare.sh` 从上一轮服务器工作目录复制小体积源码，通过符号链接复用既有轨迹和单层捕获，并核对基线文件。仓库公开版的 `window_kernel.py` 与前次实际部署的文件哈希不同。实际版本、源码和输入 SHA-256 在[公开复现协议](../../../results/kda_w16_readout/protocol.json)中。

```bash
variant=deployment_variants/20261205/kda_w16_readout
# Set these to the admitted local model, compiler and runtime paths.
export KDA_DEPLOY_ROOT=/path/to/ling-deployment
export KDA_RUNTIME=/path/to/sglang-env
export KDA_SGLANG_SOURCE=/path/to/sglang/python
export RECURRENT_STUDY_ASSETS=/path/to/recurrent-study-assets
export CUDA_HOME=/path/to/cuda-12.8
export CC=/path/to/host-gcc
export CXX=/path/to/host-g++
export KDA_PROFILE_GPU="$(nvidia-smi -i "${KDA_GPU_INDEX:?select the RTX 4090 index}" --query-gpu=uuid --format=csv,noheader)"

prior=/path/to/previous-fp32-leapquant-profile
out="$KDA_DEPLOY_ROOT/run/kda_w16_direct_readout_reproduction"
bash "$variant/prepare.sh" "$prior" "$out"
bash "$out/launch.sh" layer "$out"
bash "$out/launch.sh" audit "$out"
bash "$out/launch.sh" audit-controls "$out"
bash "$out/launch.sh" engine "$out"
python3 "$out/summarize.py" "$out"
```

可用 `bash "$out/launch.sh" engine-one "$out" lq_readout_w16 readout_retry` 单独运行一臂。第三个参数也接受 `native_fp32` 和 `lq_dense_w16`。

## 整模型数值核对

直接比较 B/C 的初次绝对门槛为整体相对 L2 小于 1%、单步峰值小于 4%。两套运行的 logits 不满足该门槛。对比程序将这个结果留在 `logit_qualification.json`，随后独立重跑 B 并采集同轨迹 A。带相同 prefill 哈希的两个 B 运行逐元素一致。

用于固定轨迹正式计时的核对以 A 为共同参考。C 的整体相对 L2、单步峰值、最大绝对误差和 argmax 分叉数均低于或等于 B 对 A 的实测值。资格覆盖这条固定输入。B/C 的[逐步分叉统计](../../../results/kda_w16_readout/logit_steps.jsonl)也已保存。

## 计时与证据

- `layer/layer_qualification.json` 包含同检查点快照位置 1、4、8、12、15、16、17 的读出、修正向量和记录，也记录连续滚动的 16 个写回边界。
- `layer/layer_timing.csv` 为六个轮换顺序下 256 步 CUDA Graph 的实测总时间，包含位置加一及写回。其 token 均值以实测总时间除以 256。
- `layer/phase_timing.csv` 使用单独的 16-token 图与阶段事件，每轮的位置校验在计时外。
- `logit_qualification.json` 与 `logit_steps.jsonl` 来自独立的 4K 整模型逐步 logits 诊断。诊断会拷贝 logits 到 CPU。完整 logits 张量可在服务器运行目录的 `logits-dense/logits.pt` 和 `logits-readout/logits.pt` 重读。
- `engine_timing.csv` 源于三个轮换顺序的 4K/40K 配对，预热与建图在样本计时窗口之外。
