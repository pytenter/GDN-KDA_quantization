#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export TASK="$1" DEVICE="$2" ABL_MODE="$3" ABL_PANEL="$here" AUDIT_HASH="$5"
rep="$4"
suite=online
if [[ "$ABL_MODE" = ar ]]; then suite=ar; fi
if [[ "$ABL_MODE" = qualify ]]; then suite=qualify; export QUAL_CAP=64; fi
sha256sum --quiet -c frozen.sha256
test "$(sha256sum frozen.sha256 | cut -d' ' -f1)" = "$AUDIT_HASH"
cd "${GDN_RUNTIME_ROOT:?set private runtime root}"
exec 9>"/tmp/gdn-replay-long-gpu$DEVICE.lock"
flock -n 9 || exit 72
export MOTIVATION_GPU=$(awk -F', ' -v i="$DEVICE" '$1==i{print $2}' ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
export EXT_GPU_UUID="$MOTIVATION_GPU"
source src/env_gpu.sh
export PYTHONPATH="$here/src:$PYTHONPATH" SMOKE=0 EXT_PROFILE=0
export TRITON_CACHE_DIR="$here/cache/$2/triton" FLASHINFER_WORKSPACE_BASE="$here/cache/$2"
out="$here/out/$TASK"
mkdir -p "$out"
"$python" -B -u "$here/src/online3.py" "$out" --suite "$suite" --tuning "$here/config.json" --repeat "$rep"
test -s "$out/complete.json"
