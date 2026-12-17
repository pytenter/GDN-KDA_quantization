#!/bin/bash
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd)
export DEVICE=$1 ABL_MODE=$2 TASK="$2-$1-$3"
suite=online
case "$ABL_MODE" in
 qualify) suite=qualify; export QUAL_CAP=64; panel=old;;
 main|swap|div|smoke|off|cost) panel=old;;
 hi|highref) panel=high;;
 ar) panel=high; suite=ar;;
 gp) panel=gp;;
 gpar) panel=gp; suite=ar;;
 *) exit 12;;
esac
export ABL_PANEL="$base/$panel"
old=${GDN_DEPLOY_ROOT:?Set GDN_DEPLOY_ROOT to the verified base deployment}
cd "$old"
exec 9>"/tmp/gdn-replay-long-gpu$DEVICE.lock"
flock -n 9 || exit 72
export MOTIVATION_GPU=$(awk -F', ' -v i="$DEVICE" '$1==i{print $2}' ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
export EXT_GPU_UUID="$MOTIVATION_GPU"
source src/env_gpu.sh
export PYTHONPATH="$base/src:$PYTHONPATH" SMOKE=0 EXT_PROFILE=0
export TRITON_CACHE_DIR="$base/cache/$1/triton" FLASHINFER_WORKSPACE_BASE="$base/cache/$1"
out="$base/out/$TASK"
mkdir -p "$out"
"$python" -B -u "$base/src/online3.py" "$out" --suite "$suite" --tuning "$base/config.json" --repeat "$3" >>"$out/engine.log" 2>&1
test -s "$out/complete.json"
