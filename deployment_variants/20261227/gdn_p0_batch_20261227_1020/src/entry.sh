#!/bin/bash
set -euo pipefail
umask 077
: "${D_HOME:?}" "${PARENT:?}" "${D_GO:?}" "${D_UUID:?}"
[[ "$D_GO" == validated && "$D_HOME" != "$PARENT" && -s "$D_HOME/ops/released.json" ]]
export DEVICE=$1
[[ $DEVICE == 0 || $DEVICE == 1 ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$D_UUID" MOTIVATION_GPU="$D_UUID" EXT_GPU_UUID="$D_UUID"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)" = "$D_UUID"
source "$CT_ORIGIN/base.sh"
if [[ $2 == 9B ]];then M="$V/models/Qwen3.5-9B";else test "$2" = 4B;fi
export M
source "$V/src/env_gpu.sh"
test "$PY" = "$D_PY"
test "$CUDA_VISIBLE_DEVICES" = "$D_UUID"
export W="$D_HOME/runtime/$2"
export PYTHONPATH="$D_HOME/src:$D_HOME/overlay:$W/src:$PYTHONPATH"
export GDN_COMPACT=1 SMOKE=0 EXT_PROFILE=0 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
cache="$D_HOME/cache/$1"
mkdir -p "$cache"
export TRITON_CACHE_DIR="$cache/triton" FLASHINFER_WORKSPACE_BASE="$cache" HF_MODULES_CACHE="$cache/modules"
export CUDA_CACHE_PATH="$cache/nv" TORCH_EXTENSIONS_DIR="$cache/torch_ext" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export SGLANG_JIT_CACHE_DIR="$cache/jit"
cd "$D_HOME"
sha256sum --quiet -c ops/live.sha256
cd "$V"
if [[ "$3" == slots ]];then
 "$PY" -B -u "$D_HOME/src/slot_test.py" "$D_HOME/ops/slots_$DEVICE.tmp"
 mv "$D_HOME/ops/slots_$DEVICE.tmp" "$D_HOME/ops/slots_$DEVICE.json"
else
 "$PY" -B -u "$D_HOME/src/one.py"
fi
