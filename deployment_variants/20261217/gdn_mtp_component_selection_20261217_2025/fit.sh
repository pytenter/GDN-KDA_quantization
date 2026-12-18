#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
sha256sum --quiet -c frozen.sha256
cd "${GDN_RUNTIME_ROOT:?set private runtime root}"
exec 9>/tmp/gdn-replay-long-gpu1.lock
flock -n 9 || exit 72
export MOTIVATION_GPU=$(awk -F', ' '$1==1{print $2}' ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
source src/env_gpu.sh
export TRITON_CACHE_DIR="$here/cache" CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$here"
"$python" -B -u train.py "$1"
test -s trained/summary.json
