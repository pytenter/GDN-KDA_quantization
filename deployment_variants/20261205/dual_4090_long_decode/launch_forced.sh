#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
model=$1
arm=$2
cap=$3
label=$4
case "$model" in
    gdn) gpu=${GDN_KDA_GPU_LING_0:?set GDN_KDA_GPU_LING_0} ;;
    kda) gpu=${GDN_KDA_GPU_LING_1:?set GDN_KDA_GPU_LING_1} ;;
    *) exit 2 ;;
esac
case "$arm" in fp|leap|full|rift) ;; *) exit 2 ;; esac
exec 9>"$root/$model.lock"
flock -n 9
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$gpu"; then
    echo "GPU occupied" >&2
    exit 3
fi
out="$root/$label"
mkdir "$out"
cd "$root/../.."
export CUDA_VISIBLE_DEVICES="$gpu" DUAL_MODEL="$model" DUAL_ARM="$arm" DUAL_CAP="$cap" STAGE0_MODEL="$model"
export STAGE0_SPEC_EVIDENCE="$out" STAGE0_SPEC_ON=0 STAGE0_SPEC_AUDIT=0 RIFT_ACTION=timing RIFT_ARM=A
if [[ "$arm" == full || "$arm" == rift ]]; then
    export STAGE0_SPEC_ON=1
    if [[ "$arm" == full ]]; then export RIFT_ARM=B; else export RIFT_ARM=D; fi
fi
if [[ "$label" == *-check && "$arm" != fp ]]; then
    export DUAL_GATE=1 STAGE0_SPEC_AUDIT=1 RIFT_ACTION=gate
fi
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export PYTHONPATH=/srv/recurrent-assets/src/sglang-v0.5.19/python
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit.code"' EXIT
if [[ "$model:$arm:${DUAL_GATE:-0}" == gdn:leap:1 ]]; then
    PYTHONPATH="$root:$PWD:$PYTHONPATH" "$py" -B -c 'import json; from check_gdn import check; print(json.dumps(check()))' \
        > "$out/kernel-check.json" 2> "$out/kernel-check.log"
fi
"$py" -u -B "$root/forced_replay.py" > "$out/worker.log" 2>&1
