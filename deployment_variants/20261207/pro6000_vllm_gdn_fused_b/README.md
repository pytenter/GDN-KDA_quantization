# PRO 6000 上的 GDN 四候选联合读出

比较 FP32-B、共享检查点 LeapQuant-B、四候选联合读出 LeapQuant-B。三组复用原来的 32 条 32,768-token Qwen3.5-9B 输入、真 batch 32、完整草稿和目标历史、16 路分组 split-KV 和 CUDA Graph。每组新测三次，按轮交错。历史共享版的正式收据用来锁定协议。

融合版用 `PRO6000_GDN_SHARED_VERIFY=1` 和 `PRO6000_GDN_FUSED_VERIFY=1`。只在同一 W16 内联合读出候选，跨 W16 沿用原来的验证与写回。共享版仅打开第一个开关。资格核验覆盖 logits、接受长度和回滚。

融合 TileLang 内核按请求和 value head 分块，一次从显存把 INT8 残差、scale、rank-4 因子和窗口记录载入共享内存。每对候选共用一个八列 MMA 操作数，四个候选的检查点投影完成后，再按顺序计算有依赖的 W16 更新。每一步保持原版的 BF16 K/U 舍入顺序。残差乘 V scale 后独立舍入再加 rank-4 补偿，避免编译器把两步合为 FFMA。候选的 W/P 和步数仍写入现有槽，供下一轮选择已接受前缀。

在 PRO 6000 项目根目录执行，使用独立目录保留同级部署源码。若上次结果归档在服务器其他目录，将 `prior` 指向含上一轮原始收据的目录。

```bash
run="$PWD/run/pro6000_fused_gdn_b_20261207"
prior="$PWD/run/pro6000_shared_gdn_b_20261207"
ref="$prior/formal/shared-leapquant-b-b32-r1/1796624280025292090"
base=$PRO6000_ASSETS
mkdir -p "$run/source" "$run/qualification"
cp -a deployment_variants/20261207/pro6000_* "$run/source/"
src="$run/source/pro6000_vllm_gdn_fused_b"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"

python -B "$src/qualify_kernel.py" --out "$run/qualification/kernel-check.json"
for mode in shared fused; do
  python -B "$src/qualify_model.py" run --implementation "$mode" --out "$run/qualification/$mode-model"
done
python -B "$src/qualify_model.py" compare \
  --shared "$run/qualification/shared-model" --fused "$run/qualification/fused-model" \
  --out "$run/qualification/model-check.json"
python -B "$src/admit.py" "$run/qualification"
bash "$src/launch.sh" "$run" \
  --reference "$ref" --admission "$run/qualification/admission.json"
```

正式计时覆盖预填充、预热、捕图全部结束后 64 个满批验证轮，两端同步 GPU。固定轮数测速忽略 EOS。吞吐按计时段所有请求实际提交的输出 token 除以时间。

`timing.csv` 保存每次的吞吐、轮耗时、提交 token 数和收据哈希。`summary.json` 保存逐轮加速比、节省的毫秒数、达到 0.60 ms 与 FP32 吞吐的判断，以及共享和融合两版的逐题输出哈希和逐轮提交量对照。原始 `manifest.json`、`timing.json`、`target_verifier.json`、进程日志和退出状态留在各次运行目录。带相同参数运行 `paired.py --report-only` 可以从原始收据复算。
