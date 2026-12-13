#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?result directory}
shift
[[ "$name" =~ ^[[:alnum:]_-]+$ ]]
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated RTX 4090 UUID}
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    name=$1
    shift
    [[ ! -e results/$name && ! -e ops/$name.exit ]]
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > "ops/$name.start"
    rc=0
    bash source/launch.sh "results/$name" --reference results/qual-k0 "$@" > "logs/$name.log" 2>&1 || rc=$?
    printf "%s\n" "$rc" > "ops/$name.exit"
    date -u +%FT%TZ > "ops/$name.end"
    exit "$rc"
' depth-scan "$name" "$@"
