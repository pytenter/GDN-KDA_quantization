#!/bin/bash
set -euo pipefail
machine=$1
if [[ "$machine" == original ]]; then
  cd '/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/cohorts/kda_176k'
  ops='/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201'
  export CUDA_VISIBLE_DEVICES=GPU-ea000002-0000-4000-8000-000000000002
else
  cd '/srv/recurrent-rental/kda-176k-20261201/slot0'
  ops='/srv/recurrent-rental/kda-176k-20261201/ops'
  export CUDA_VISIBLE_DEVICES=GPU-ea000003-0000-4000-8000-000000000003
  export TRITON_CACHE_DIR='/srv/recurrent-rental/kda-176k-20261201/cache/slot0/triton' CUDA_CACHE_PATH='/srv/recurrent-rental/kda-176k-20261201/cache/slot0/cuda' XDG_CACHE_HOME='/srv/recurrent-rental/kda-176k-20261201/cache/slot0'
fi
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
export PYTHONPATH=/srv/recurrent-assets/src/sglang-v0.5.19/python
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
exec "$py" -Bu "$ops/prefill_probe.py" "$machine" "$ops/prefill_comparison"
