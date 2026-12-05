#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "${2:?existing run directory}" && pwd -P)
stage=${1:?layer, audit, audit-controls, engine or engine-one}
deploy=${KDA_DEPLOY_ROOT:?set the admitted Ling deployment root}
runtime=${KDA_RUNTIME:?set the SGLang Python environment directory}
sglang=${KDA_SGLANG_SOURCE:?set the SGLang checkout Python directory}
gpu=${KDA_PROFILE_GPU:?set the measured physical GPU UUID}
: "${CUDA_HOME:?set CUDA 12.8 toolchain directory}" "${CC:?set host C compiler}" "${CXX:?set host C++ compiler}"
: "${RECURRENT_STUDY_ASSETS:?set the admitted recurrent-study assets directory}"
cd "$root"
exec 9>"$deploy/ops/gpu-check.lock"
flock -n 9
test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$gpu"
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
test -z "$busy"
export CUDA_VISIBLE_DEVICES="$gpu" KDA_PROFILE_MODEL="$deploy/models/Ling-3.0-tiny"
export DUAL_MODEL=kda STAGE0_MODEL=kda STAGE0_SPEC_ON=0 STAGE0_SPEC_AUDIT=0 RIFT_ARM=A RIFT_ACTION=timing
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME CC CXX RECURRENT_STUDY_ASSETS
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC"
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$root/source:$deploy/ops/ada:$deploy/source/gpu2:$sglang"
export XDG_CACHE_HOME="$deploy/cache" HF_HOME="$deploy/cache/hf"
export TRITON_CACHE_DIR="$deploy/cache/triton" FLASHINFER_WORKSPACE_BASE="$deploy/cache/flashinfer"
export CUDA_CACHE_PATH="$deploy/cache/cuda"
py="$runtime/bin/python"
run_engine() (
  mode=$1 label=$2 path=$3
  export KDA_PROFILE_MODE="$mode" KDA_DECODE_ARM="$path" STAGE0_SPEC_EVIDENCE="$root/$label"
  case "$path" in
    native_fp32) export DUAL_ARM=fp ;;
    lq_dense_w16|lq_readout_w16) export DUAL_ARM=leap ;;
    *) exit 2 ;;
  esac
  mkdir "$STAGE0_SPEC_EVIDENCE"
  trap 'rc=$?; printf "%s\n" "$rc" > "$STAGE0_SPEC_EVIDENCE/exit.code"' EXIT
  printf '%s %s %s\n' "$(date -Is)" "$label" "$path"
  "$py" -B -u "$root/source/engine_profile.py" > "$STAGE0_SPEC_EVIDENCE/worker.log" 2>&1
)
run_layer() (
  label=${1:-layer}
  mkdir "$root/$label"
  trap 'rc=$?; printf "%s\n" "$rc" > "$root/$label/exit.code"' EXIT
  "$py" -B -u "$root/source/layer_profile.py" "$root/capture/layer0.pt" "$root/$label" > "$root/$label/worker.log" 2>&1
)
check_layer() {
  "$py" -B -c 'import json; q=json.load(open("layer/layer_gate.json")); assert q["advance_to_model_timing"]'
}
check_model() {
  check_layer
  "$py" -B -c 'import json; assert json.load(open("numeric_timing_admission.json"))["qualified"]'
}
case "$stage" in
  layer) run_layer "${3:-layer}" ;;
  audit)
    check_layer
    run_engine audit logits-dense lq_dense_w16
    run_engine audit logits-readout lq_readout_w16
    "$py" -B "$root/source/compare_logits.py" "$root" --observe-only
    ;;
  audit-controls)
    run_engine audit logits-native native_fp32
    run_engine audit logits-dense-repeat lq_dense_w16
    "$py" -B "$root/source/compare_logits.py" "$root" --reference native --candidate dense --report logit_native_vs_dense --observe-only
    "$py" -B "$root/source/compare_logits.py" "$root" --reference native --candidate readout --report logit_native_vs_readout --observe-only
    "$py" -B "$root/source/compare_logits.py" "$root" --reference dense --candidate dense-repeat --report logit_dense_repeat --observe-only
    "$py" -B "$root/source/compare_logits.py" "$root" --admit
    ;;
  engine-one)
    check_model
    run_engine full "${4:?output label}" "${3:?KDA decode variant}"
    ;;
  engine)
    check_model
    arms=(native_fp32 lq_dense_w16 lq_readout_w16)
    for spec in '0 1 2' '1 2 0' '2 0 1'; do
      ((round=${round:-0}+1))
      for arm in $spec; do
        run_engine full "pair-$round-${arms[arm]}" "${arms[arm]}"
      done
    done
    ;;
  *) exit 2 ;;
esac
