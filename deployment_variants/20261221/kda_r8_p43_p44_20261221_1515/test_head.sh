#!/usr/bin/env bash
set -euo pipefail
source env4.sh
export P2_GPU_UUID=$("$PY" -c "import json;print(json.load(open('manifest.json'))['cards']['A'])")
export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID"
exec 8>"/tmp/.kda-p2-$P2_GPU_UUID.lock"; flock -n 8
test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$E4:$E4/panel/src:$PYTHONPATH" TRITON_CACHE_DIR="$E4/panel/cache/1/triton" CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export CUDA_HOME=$P2_TOOLCHAIN_ROOT/toolchains/ling-aime26-cuda-12.8
export CC=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
"$PY" -uB test_head.py "$@"
