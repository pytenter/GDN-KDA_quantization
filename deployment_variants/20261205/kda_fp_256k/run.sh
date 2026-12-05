#!/usr/bin/env bash
set -euo pipefail
umask 077
export FP_SLOT="${1:?slot a/b/c}"
case "$FP_SLOT" in
    a) uuid=${GDN_KDA_GPU_RENTAL_A:?set GDN_KDA_GPU_RENTAL_A} ;;
    b) uuid=${GDN_KDA_GPU_RENTAL_B:?set GDN_KDA_GPU_RENTAL_B} ;;
    c) uuid=${GDN_KDA_GPU_RENTAL_C:?set GDN_KDA_GPU_RENTAL_C} ;;
    *) exit 2 ;;
esac
export LING_DEPLOY_ROOT=/srv/recurrent-rental/ling-kda-20261204
camp="$LING_DEPLOY_ROOT/fp-state-256k-canonical60-20261204"
slotdir="$camp/slots/$FP_SLOT"
release=$(cd "$(dirname "$0")" && pwd -P)
cd "$release"
sha256sum -c --quiet SHA256SUMS
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$uuid"
runtime=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26
stage="$LING_DEPLOY_ROOT/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
export PYTHONPATH="$release:$LING_DEPLOY_ROOT/ops/ada:$stage:$LING_DEPLOY_ROOT/source/gpu2:/srv/recurrent-assets/src/sglang-v0.5.19/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX" PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$LING_DEPLOY_ROOT/cache" HF_HOME="$LING_DEPLOY_ROOT/cache/hf"
export TRITON_CACHE_DIR="$LING_DEPLOY_ROOT/cache/triton" FLASHINFER_WORKSPACE_BASE="$LING_DEPLOY_ROOT/cache/flashinfer"
export CUDA_CACHE_PATH="$LING_DEPLOY_ROOT/cache/cuda" RECURRENT_STUDY_ASSETS=/srv/recurrent-assets
mkdir -p "$slotdir/attempts"
exec 8>"$slotdir/queue.lock"
flock -n 8
if [[ -f "$slotdir/complete.json" ]]; then exit 0; fi
export FP_ATTEMPT
FP_ATTEMPT=$(mktemp -d "$slotdir/attempts/run.XXXXXXXX")
printf '%s\n' "$FP_ATTEMPT" > "$slotdir/current.tmp"
mv "$slotdir/current.tmp" "$slotdir/current"
printf '%s\n' "$$" > "$FP_ATTEMPT/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$FP_ATTEMPT/exit.code"' EXIT
exec >> "$FP_ATTEMPT/process.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$runtime/bin/python" -B -u "$release/control.py" "$FP_SLOT"
printf '%s\n' "Waiting for previous workload on $uuid"
date -u -Iseconds > "$FP_ATTEMPT/waiting.utc"
exec 9>"$LING_DEPLOY_ROOT/ops/gpu-check.lock"
while true; do
    flock 9
    active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -z "$active" ]]; then break; fi
    flock -u 9
    sleep 10
done
export CUDA_VISIBLE_DEVICES="$uuid"
date -u -Iseconds > "$FP_ATTEMPT/gpu-acquired.utc"
"$runtime/bin/python" -B -u "$release/formal.py"
