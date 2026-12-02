#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
kind=$1
stage=$2
shift 2
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ $kind == gdn ]]; then
    py=/srv/recurrent-assets/experiments/QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1/runtime/python_env/bin/python
    export CUDA_VISIBLE_DEVICES=GPU-ea000001-0000-4000-8000-000000000001
elif [[ $kind == kda ]]; then
    py=/srv/recurrent-assets/.conda/envs/ling-kda/bin/python
    export CUDA_VISIBLE_DEVICES=GPU-ea000002-0000-4000-8000-000000000002
    export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 TRITON_F32_DEFAULT=ieee
    if [[ $stage == generate ]]; then
        py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
        export PYTHONPATH=/srv/recurrent-assets/src/sglang-v0.5.19/python
        export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
        export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
        export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
        export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
        export PATH="${py%/*}:$CUDA_HOME/bin:$PATH"
    fi
else
    echo 'Choose gdn or kda' >&2
    exit 2
fi
case "$stage" in
    score|manifest|summarize|export_masks|endpoint_protocol) export CUDA_VISIBLE_DEVICES='' ;;
esac
if [[ $kind == kda && $stage == generate && -s run/kda_fused/handover/active_backend.json && ${KDA_ORIGINAL_REFERENCE:-0} != 1 ]]; then
    exec "$py" -u -B kda_fused_run.py generate "$@"
fi
case "$stage" in
    capture|fit|replay|generate|check|offline|endpoint_protocol|score|summarize|export_masks|paired_readouts) exec "$py" -u -B "$stage.py" "$kind" "$@" ;;
    manifest) exec "$py" -u -B manifest.py "$kind" "$@" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
