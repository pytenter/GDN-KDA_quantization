#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
python=$(command -v "${GDN_BENCH_PYTHON:-python3}")
export PYTHONPATH="$root/runtime/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TRITON_CACHE_DIR="$root/cache/triton" FLASHINFER_WORKSPACE_BASE="$root/cache"
export CUDA_VISIBLE_DEVICES=${MOTIVATION_GPU:?Set MOTIVATION_GPU to the allocated SM89 device UUID}
export MOTIVATION_ROOT="$root"
exec "$python" -B -u "$root/source/runner.py" "$@"
