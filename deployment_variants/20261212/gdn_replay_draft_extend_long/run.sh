#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated RTX 4090 UUID}
export CUDA_VISIBLE_DEVICES="$MOTIVATION_GPU"
export GDN_VERIFY_ROUTE=grouped
unset GDN_VERIFY_CHECK
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    [[ ! -e results/winner && ! -e ops/winner.exit ]]
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > ops/winner.start
    rc=0
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:3 \
        -o results/winner-nodes bash source/launch.sh aime30 1 results/winner > logs/winner.log 2>&1 || rc=$?
    printf "%s\n" "$rc" > ops/winner.exit
    date -u +%FT%TZ > ops/winner.end
    exit "$rc"
'
