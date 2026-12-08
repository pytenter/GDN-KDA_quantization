#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
base=$(cd "$root/../.." && pwd)
cd "$root"
export PRO_MODEL=$1 PRO_PRECISION=$2 PRO_POLICY=$3 PRO_BATCH=$4
export PRO_PHASE=$5 PRO_STEPS=$6
context=$7
repeat=$8
plan=$9
export GDN_EVIDENCE=${10}
export DRAFT_KV_POLICY=$PRO_POLICY DRAFT_KV_BUDGET=${11:-0}
export CUDA_VISIBLE_DEVICES="${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}" CUDA_HOME=/usr/local/cuda-12.8
export FLASHINFER_CUDA_ARCH_LIST=12.0a
export PATH="$base/env/sglang/bin:$CUDA_HOME/bin:/usr/bin:/bin"
export PYTHONPATH="$root/source:$base/vendor/sglang/python"
export TRITON_CACHE_DIR="$base/env/cache/sglang-triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir "$GDN_EVIDENCE"
trap 'code=$?; printf "%s\n" "$code" > "$GDN_EVIDENCE/exit.code"' EXIT
exec 9>>"$base/gpu.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
if [[ "$PRO_MODEL" == kda && "$PRO_POLICY" != A && -f "$root/inputs/kda-verify-backend.json" ]]; then
    verify_backend=$(python -c 'import json; print(json.load(open("inputs/kda-verify-backend.json"))["backend"])')
    if [[ "$verify_backend" == "batched split-KV full-history MLA" ]]; then
        export PRO_KDA_VERIFY_FAST=1
    fi
fi
if [[ "$PRO_MODEL" == gdn && "$PRO_POLICY" =~ ^[CDF]$ ]]; then
    indexed="$GDN_EVIDENCE/indexed"
    python "$root/source/prepare_kernels.py" "$base/vendor/sglang/python/sglang/kernels/ops/attention" "$indexed"
    export PYTHONPATH="$indexed:$PYTHONPATH"
fi
python -u "$root/source/measure.py" "$base" "$root" "$plan" --context "$context" --repeat "$repeat" >"$GDN_EVIDENCE/worker.log" 2>&1
