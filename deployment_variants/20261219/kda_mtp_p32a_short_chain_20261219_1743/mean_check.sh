#!/usr/bin/env bash
set -euo pipefail
umask 077
source private/env
export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID"
exec 8>"$PWD/../.kda-p2-$CUDA_VISIBLE_DEVICES.lock"; flock -n 8
exec 9>"$PWD/ops/single.lock";flock -n 9
test "$(hostname)" = "$P2_HOST"
test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=$P2_TOOLCHAIN_ROOT/toolchains/ling-aime26-cuda-12.8
export CC=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export PYTHONPATH="$PWD/src:$P2_TOOLCHAIN_ROOT/src/sglang-v0.5.19/python"
export TRITON_CACHE_DIR="$PWD/cache/triton" TORCH_EXTENSIONS_DIR="$PWD/cache/torch" CUDA_CACHE_PATH="$PWD/cache/cuda"
export PATH="$P2_TOOLCHAIN_ROOT/.conda/envs/ling-sglang-aime26/bin:$CUDA_HOME/bin:$PATH"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
"$PY" -B mean_check.py >ops/synthetic.log 2>ops/mean-check.stderr
"$PY" - <<'PY'
from shared import *
z=read('ops/synthetic.log') if len(Path('ops/synthetic.log').read_text().strip().splitlines())==1 else json.loads(Path('ops/synthetic.log').read_text().strip().splitlines()[-1])
put('results/mean_check.json',z)
print(z)
PY
