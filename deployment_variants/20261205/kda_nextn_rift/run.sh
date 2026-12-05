#!/usr/bin/env bash
set -euo pipefail
umask 077
export RIFT_ARM="${1:?B, C or D}"
case "$RIFT_ARM" in
    B) uuid=${GDN_KDA_GPU_RENTAL_A:?set GDN_KDA_GPU_RENTAL_A} ;;
    C) uuid=${GDN_KDA_GPU_RENTAL_B:?set GDN_KDA_GPU_RENTAL_B} ;;
    D) uuid=${GDN_KDA_GPU_RENTAL_C:?set GDN_KDA_GPU_RENTAL_C} ;;
    *) exit 2 ;;
esac
export LING_DEPLOY_ROOT=/srv/recurrent-rental/ling-kda-20261204
export BCD_RUN="$LING_DEPLOY_ROOT/leapquant-nextn-bcd-256k-20261204"
release=$(cd "$(dirname "$0")" && pwd -P)
cd "$release"
sha256sum -c --quiet SHA256SUMS
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$uuid"
exec 9>"$LING_DEPLOY_ROOT/ops/gpu-check.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$BCD_RUN/attempts/$RIFT_ARM"
exec 8>"$BCD_RUN/attempts/$RIFT_ARM/queue.lock"
flock -n 8
if [[ -f "$BCD_RUN/endpoints/$RIFT_ARM/complete.json" ]]; then exit 0; fi
attempt=$(mktemp -d "$BCD_RUN/attempts/$RIFT_ARM/run.XXXXXXXX")
printf '%s\n' "$attempt" > "$BCD_RUN/attempts/$RIFT_ARM/current.pending"
mv "$BCD_RUN/attempts/$RIFT_ARM/current.pending" "$BCD_RUN/attempts/$RIFT_ARM/current"
printf '%s\n' "$$" > "$attempt/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$attempt/exit.code"' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" STAGE0_UUID="$uuid" STAGE0_MODEL=kda STAGE0_SPEC_ON=1
export STAGE0_PARENT="$LING_DEPLOY_ROOT/source/gpu2"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
runtime=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$LING_DEPLOY_ROOT/cache" HF_HOME="$LING_DEPLOY_ROOT/cache/hf"
export TRITON_CACHE_DIR="$LING_DEPLOY_ROOT/cache/triton" FLASHINFER_WORKSPACE_BASE="$LING_DEPLOY_ROOT/cache/flashinfer"
export CUDA_CACHE_PATH="$LING_DEPLOY_ROOT/cache/cuda" RECURRENT_STUDY_ASSETS=/srv/recurrent-assets
stage="$LING_DEPLOY_ROOT/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
export PYTHONPATH="$release:$LING_DEPLOY_ROOT/ops/ada:$stage:$LING_DEPLOY_ROOT/source/gpu2:/srv/recurrent-assets/src/sglang-v0.5.19/python"
mkdir "$attempt/gate" "$attempt/formal"
DUAL_GATE=1 STAGE0_SPEC_AUDIT=1 RIFT_ACTION=gate STAGE0_SPEC_EVIDENCE="$attempt/gate" \
    "$runtime/bin/python" -B -u "$release/formal.py" > "$attempt/gate/process.log" 2>&1
test -f "$attempt/gate/qualified.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
DUAL_GATE=0 STAGE0_SPEC_AUDIT=0 RIFT_ACTION=formal STAGE0_SPEC_EVIDENCE="$attempt/formal" \
    "$runtime/bin/python" -B -u "$release/formal.py" > "$attempt/formal/process.log" 2>&1
