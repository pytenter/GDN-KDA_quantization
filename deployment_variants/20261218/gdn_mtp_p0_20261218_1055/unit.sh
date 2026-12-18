#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
n=$1;d=$2
base=$PWD
mkdir "$n"
cd "$n"
cp ../tools/{unit_gpu,align_attention,numeric,coherent}.py .
sha256sum *.py >code.sha256
exec 9>"/tmp/gdn-replay-long-gpu$d.lock";flock -n 9||exit 72
export MOTIVATION_GPU=$(awk -F', ' -v i="$d" '$1==i{print $2}' "${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"/ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i "$d" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$d" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
source "${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"/src/env_gpu.sh
export TRITON_CACHE_DIR="$PWD/cache" FLASHINFER_WORKSPACE_BASE="$PWD/cache"
"$python" -B -u unit_gpu.py result.json
