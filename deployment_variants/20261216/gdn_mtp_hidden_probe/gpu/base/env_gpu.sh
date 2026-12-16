#!/usr/bin/env bash
# Bind the existing qualified Python and SGLang to the allocated GPU.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python="${GDN_BENCH_PYTHON:?Set GDN_BENCH_PYTHON}"
export PYTHONPATH="$root/runtime/python:${GDN_ANALYSIS_PATH:-$root/analysis-libs}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:?Set CUDA_HOME}"
export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$root/cache/triton" FLASHINFER_WORKSPACE_BASE="$root/cache"
export CUDA_VISIBLE_DEVICES=${MOTIVATION_GPU:?allocated RTX 4090 UUID}
export MOTIVATION_ROOT="$root"
