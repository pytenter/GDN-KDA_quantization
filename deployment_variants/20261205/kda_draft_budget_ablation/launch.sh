#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=$(cd "${KDA_DEPLOY_ROOT:?admitted Ling deployment directory}" && pwd -P)
orig="$base/leapquant-nextn-bcd-256k-20261204"
prior=76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8
release="$orig/releases/$prior"
phase="${1:?phase}"
arm="${2:?arm}"
jobs="${3:?jobs file}"
label="${4:?label}"
budget="${5:?history budget}"
reference_arm=D
uuid="${SPEED_GPU:?checked GPU UUID}"
shift 5
here=$(pwd -P)
if [[ -e "$here/hold-experimental-sequence" ]]; then exit 75; fi
[[ -e "/proc/$$/fd/8" ]]
[[ "$(readlink "/proc/$$/fd/8")" = "$base/ops/gpu-check.lock" ]]
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$uuid"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$release" && sha256sum -c --quiet SHA256SUMS)
test "$(sha256sum "$release/SHA256SUMS" | cut -d' ' -f1)" = "$prior"
ref=$(cat "$orig/attempts/$reference_arm/current")
test "$(cat "$ref/exit.code")" = "0"
export DRAFT_HISTORY_BUDGET="$budget"
export SPEED_ARM="$arm" SPEED_PHASE="$phase" SPEED_RUN_ROOT="$here"
case "$arm" in C|D) export RIFT_ARM="$arm";; E|F) export RIFT_ARM=D;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$uuid" STAGE0_UUID="$uuid" STAGE0_MODEL=kda STAGE0_SPEC_ON=1
export STAGE0_PARENT="$base/source/gpu2"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME="${CUDA_HOME:?CUDA 12.8 toolkit}"
export CC="${CC:?C compiler}"
export CXX="${CXX:?C++ compiler}"
export RECURRENT_STUDY_ASSETS="${RECURRENT_STUDY_ASSETS:?shared deployment assets}"
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
runtime="${KDA_RUNTIME:?SGLang Python environment}"
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf"
export TRITON_CACHE_DIR="$base/cache/triton" FLASHINFER_WORKSPACE_BASE="$base/cache/flashinfer"
export CUDA_CACHE_PATH="$base/cache/cuda"
stage="$base/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
export PYTHONPATH="$here/source:$release:$base/ops/ada:$stage:$base/source/gpu2:${KDA_SGLANG_SOURCE:?SGLang checkout Python directory}"
export RIFT_ACTION=formal STAGE0_SPEC_AUDIT=0 DUAL_GATE=0
if [[ "$phase" == qual ]]; then export STAGE0_SPEC_AUDIT=1 DUAL_GATE=1; fi
if [[ "$phase" == qual ]]; then export RIFT_ACTION=profile; fi
mkdir -p "$here/attempts"
attempt=$(mktemp -d "$here/attempts/$label.XXXXXXXX")
printf '%s\n' "$attempt" > "$here/attempts/$label.current"
printf '%s\n' "$$" > "$attempt/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$attempt/exit.code"' EXIT
export STAGE0_SPEC_EVIDENCE="$attempt"
"$runtime/bin/python" -B -u "$here/source/run_speed.py" "$here" "$ref/formal/manifest.json" "$jobs" "$@" > "$attempt/worker.log" 2>&1
