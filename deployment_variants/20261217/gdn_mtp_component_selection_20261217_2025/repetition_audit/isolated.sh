#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
dir="$PWD"
exec 9>/tmp/gdn-replay-long-gpu0.lock
flock -n 9 || exit 72
export MOTIVATION_GPU=$(awk -F', ' '$1==0{print $2}' "${GDN_RUNTIME_ROOT:?set private runtime root}"/ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
source "${GDN_RUNTIME_ROOT:?set private runtime root}"/src/env_gpu.sh
cd "$dir"
test ! -e comparison.json
"$python" -Bu isolated.py ../rep1/out/probe
