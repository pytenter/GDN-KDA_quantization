#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export MOTIVATION_GPU=${MOTIVATION_GPU:?Allocated RTX 4090 UUID}
export GDN_TUNE_MODE=capture GDN_VERIFY_ROUTE=grouped
unset GDN_VERIFY_CHECK
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    [[ ! -e results/capture && ! -e ops/capture.exit ]]
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > ops/capture.start
    set +e
    bash source/launch.sh aime30 1 results/capture > logs/capture.log 2>&1
    result=$?
    set -e
    printf "%s\n" "$result" > ops/capture.exit
    date -u +%FT%TZ > ops/capture.end
    exit "$result"
'
