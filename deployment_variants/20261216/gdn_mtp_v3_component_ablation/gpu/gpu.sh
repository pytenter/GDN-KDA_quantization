#!/usr/bin/env bash
set -euo pipefail
# gpu.sh DEVICE qualify|fork|natural|stress REPEAT [pilot|panel]
base=$(cd "$(dirname "$0")" && pwd)
export DEVICE=$1 ABL_MODE=$2 TASK="$1-$3" ABL_PANEL="$base/$4"
test "$4" = pilot || test "$4" = panel
test "$1" = 0 || test "$1" = 1
export MOTIVATION_ROOT="$(realpath "$V3_ROOT")"
pythonbin="$V3_PYTHON"
export MOTIVATION_GPU="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$MOTIVATION_GPU" EXT_GPU_UUID="$MOTIVATION_GPU"
export PYTHONPATH="$base/src:$MOTIVATION_ROOT/runtime/python:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export TRITON_CACHE_DIR="$base/cache/$1/triton" FLASHINFER_WORKSPACE_BASE="$base/cache/$1"
exec 9>"/tmp/gdn-replay-long-gpu$DEVICE.lock"
flock -n 9 || exit 72
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
suite=online
case "$ABL_MODE" in
 qualify) suite=qualify;test "$3" = 0 ;;
 natural|stress|fork)
 test -f "$base/out/pilot/qualify-$1-0/native-vs-segmented.json"
 "$pythonbin" "$base/check_panel.py" "$base" "$4" ;;
 *) exit 22;;
esac
out="$base/out/$4/$ABL_MODE-$1-$3"
mkdir -p "$out"
cd "$MOTIVATION_ROOT"
"$pythonbin" -B -u "$base/src/online3.py" "$out" --suite "$suite" --tuning "$base/config.json" --repeat "$3" 2>&1 | tee -a "$out/engine.log"
test -s "$out/complete.json"
