#!/bin/bash
set -euo pipefail
umask 077
export W=$(cd "$(dirname "$0")" && pwd)
cd "$W"
export M="${M:?set MODEL path}"
export DEVICE=$1 TASK=$2 ABL_MODE=$3 Q4_LIMIT=$4 ABL_PANEL="$W"
export Q4_JOBS=$W/plans/$TASK.json
export AUDIT_HASH=$(cat "$W/plans/$TASK.sha")
exec 9>"/tmp/gdn-replay-long-gpu$DEVICE.lock"
flock -n 9 || exit 72
export MOTIVATION_GPU=$(awk -F', ' -v i="$DEVICE" '$1==i{print $2}' $V/ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
export EXT_GPU_UUID="$MOTIVATION_GPU"
source $V/src/env_gpu.sh
export PYTHONPATH="$W/src:$PYTHONPATH" SMOKE=0 EXT_PROFILE=0
export TRITON_CACHE_DIR="$W/cache/$DEVICE/triton" FLASHINFER_WORKSPACE_BASE="$W/cache/$DEVICE" TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE="$W/cache/$DEVICE/modules"
suite=online; if [[ "$ABL_MODE" == ar ]];then suite=ar;fi
mkdir -p "$W/out/$TASK"
cd $V
export PYTHONPYCACHEPREFIX="$W/cache/bytecode"
unset PYTHONDONTWRITEBYTECODE
"$python" -u "$W/src/online3.py" "$W/out/$TASK" --suite "$suite" --tuning "$W/$5" --repeat 0
test -s "$W/out/$TASK/complete.json"
