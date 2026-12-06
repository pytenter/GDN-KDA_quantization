# 在 RTX PRO 6000 上复跑 Ling KDA 4K 批量直接读出

三路使用同一个 SGLang 普通解码入口和完整解码 CUDA Graph。原生 FP32、旧 LeapQuant rank-4 INT8 W16、TileLang 批量直接读出均保持相同的 BF16 权重、MLA KV 和输入。TileLang 使用两个投影共用的 INT8 残差读取，逐通道衰减和第 16 步写回沿用原协议。 [结果与数值核对](../../../results/kda_pro6000_4k_tilelang/README.md) · [Slot 路由](source/kda_slots.py) · [TileLang 投影](source/kda_tilelang.py)

## 环境和输入

使用一张 RTX PRO 6000 Blackwell Server Edition 96 GB（SM120）。实测环境为驱动 595.58.03、600 W、CUDA Toolkit 12.8.93、Python 3.12.3、PyTorch 2.13.0+cu130、Triton 3.7.1、TileLang 0.1.12、FlashInfer 0.6.18 和 Transformers 5.12.1。SGLang 使用提交 `0bcd822377da7b5718e674eaf9c870d349424dd1`。以下命令在已安装对应 SGLang runtime、`pyarrow` 和 `hf` CLI 的 Python 环境中运行。若以源码目录加载 SGLang，将 `PRO_SGLANG_SOURCE` 指向该提交的 checkout。 [实际运行配置](../../../results/kda_pro6000_4k_tilelang/manifest.json)

从仓库根目录运行。已有同 revision 的模型和 parquet 可以直接通过路径参数使用。

```bash
repo=$(pwd -P)
bench="$repo/deployment_variants/20261206/kda_pro6000_4k_tilelang"
assets=$(mktemp -d)
work=$(mktemp -d)
hf download inclusionAI/Ling-3.0-tiny --revision e3a47d5b986e7141b6efd62597d598ebb392060d \
  --local-dir "$assets/Ling-3.0-tiny"
hf download nvidia/SPEED-Bench throughput_32k/test-00000-of-00001.parquet \
  --repo-type dataset --revision fa4e669bee2a4393c56aa8ed05a7c667897f9590 \
  --local-dir "$assets/speedbench"
python "$bench/prepare.py" "$work" --model "$assets/Ling-3.0-tiny" \
  --parquet "$assets/speedbench/throughput_32k/test-00000-of-00001.parquet"
```

准备脚本检查 41 个模型文件、parquet 和每条文本的 SHA-256。Ling 模板关闭 thinking，4K 输入保留原文开头与完整助手模板。Batch 32、128、256 取同一冻结顺序的前 32、128 或 256 条。 [模型文件哈希](../../../results/kda_pro6000_4k_tilelang/model_files.json) · [题号与输入哈希](../../../results/kda_pro6000_4k_tilelang/inputs.json)

## 数值核对和正式计时

选择有空闲显存的同型号物理卡。已有其他实验使用共享 GPU 锁时，将 `PRO_GPU_LOCK` 指向同一个锁文件。

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PRO_GPU_UUID=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)

bash "$work/source/launch.sh" qualify direct mma tilelang
bash "$work/diagnostics/launch_replay.sh" tilelang real-layer-tilelang
bash "$work/diagnostics/launch_replay.sh" dense dense-repeat reference
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python "$work/diagnostics/replay_controls.py"
bash "$work/source/launch.sh" confirmed
```

`qualify` 只跑单层诊断与固定 token 的整模型核对。真实层对照将旧版应用于候选每步实际进入的状态，检查前 15 步读出、衰减、第 16 步输出和物理写回。`confirmed` 固定使用本轮正式结果的 TileLang 实现，重用同源资格收据，按同档交错执行三轮。每轮在 prefill、建图和 8 个满批预热步之后计 64 个满批解码步。定轮数计时忽略 EOS。结果写到 `$work/results/`，再次执行 `confirmed` 会核验并复用已闭合的计时。

发布版让部署目录、GPU UUID 和锁从本机配置传入。内核、SGLang 接入与 GPU 计时文件的源哈希见发布清单。 [源哈希与复算](../../../results/kda_pro6000_4k_tilelang/manifest.json)
