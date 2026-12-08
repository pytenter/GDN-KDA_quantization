# PRO 6000 上的 GDN 完整草稿对照

对比原生 FP32 B、逐候选复制的 LeapQuant B、同窗口共享检查点的 LeapQuant B。沿用 `pro6000_vllm_gdn_six` 的 Qwen3.5-9B、输入哈希、真 batch 32、完整草稿和目标历史、16 路分组 split-KV、CUDA Graph 与 64 轮计时。每种配置新测三轮并轮换顺序。原六组收据只用来锁定协议。

通过 `PRO6000_GDN_SHARED_VERIFY=1` 为本实验的 LeapQuant B 启用共享。每个请求在同一 W16 窗口中共用一个原有候选槽的压缩检查点和 K/U 日志。各候选仅保存 FP32 的 W/P 和步数，复用已分配物理槽的空余区。下一轮读取已接受位置的记录。遇到 W16 边界，先把已接受的前缀物化到原来的槽，再逐候选走原版 step/flush。此版本保留 vLLM 的物理候选槽分配。

资格范围为固定物理槽、关闭前缀缓存、无抢占的 B 路径。模式按进程选择。候选状态的外部迁移、驱逐恢复和运行中切换模式需要独立核验。

在 PRO 6000 的项目根目录为本实验复制部署源码，下面的命令使用独立运行目录。资格流程先跑单层、再跑两个真实 32K 样本的原版和共享版。两道资格检查完成后，`admit.py` 核对结果和源码哈希。

```bash
run=./run/pro6000_shared_gdn_b_20261207
prior=./run/pro6000_gdn_32k_six_20261207
ref="$prior/formal/fp-B-b32-r1/1796621108594125628"
base=$PRO6000_ASSETS
mkdir -p "$run/source" "$run/qualification"
cp -a deployment_variants/20261207/pro6000_* "$run/source/"
src="$run/source/pro6000_vllm_gdn_shared_b"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
python -B "$src/../pro6000_vllm_lq/qualify_gdn_shared.py" --out "$run/qualification/author-check.json"
for mode in old shared; do
  python -B "$src/qualify_model.py" run --implementation "$mode" --out "$run/qualification/$mode-model"
done
python -B "$src/qualify_model.py" compare \
  --old "$run/qualification/old-model" --shared "$run/qualification/shared-model" \
  --out "$run/qualification/real-model-check.json"
python -B "$src/admit.py" "$run/qualification"
bash "$src/launch.sh" "$run" \
  --reference "$ref" --admission "$run/qualification/admission.json"
```

正式计时从全部请求完成预填充和预热后开始，两端同步 GPU，覆盖 64 个满批验证轮。固定轮数测速忽略 EOS，实际提交量按每题计时段的 token 计算。

每轮保留原始 `manifest.json`、`timing.json`、`target_verifier.json` 和实际进程退出收据。`timing.csv` 保存各次吞吐、实提交量和轮耗时。`summary.json` 保存同轮相对吞吐、共享版相对旧版节省的毫秒数、两种量化策略的输出哈希和轮提交量核对。已有合格的本轮收据可断点复用。可用同参数运行 `paired.py --report-only` 从收据复算。
