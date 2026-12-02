#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=GPU-ea000001-0000-4000-8000-000000000001
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
export PYTHONPATH=/srv/recurrent-assets/src/sglang-v0.5.19/python
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
if [[ "$1" == hf-bench ]]; then
    unset PYTHONPATH
    exec /srv/recurrent-assets/experiments/QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1/runtime/python_env/bin/python -u -B gdn_speed_fixture.py
elif [[ "$1" == fixture ]]; then
    exec "$py" -u -B gdn_kernel_check.py
fi
exec "$py" -u -B gdn_sglang.py "$@"
