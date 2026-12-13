#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:?qual or formal}
case "$phase" in qual|formal) ;; *) exit 2 ;; esac
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated GPU UUID}
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    phase=$1
    if [[ "$phase" = formal ]]; then
        [[ "$(cat ops/qual.exit)" = 0 ]]
    fi
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    date -u +%FT%TZ > "ops/$phase.start"
    rc=0
    bash source/launch.sh "results/$phase" --phase "$phase" > "logs/$phase-$stamp.log" 2>&1 || rc=$?
    printf "%s\n" "$rc" > "ops/$phase.exit"
    date -u +%FT%TZ > "ops/$phase.end"
    exit "$rc"
' paired "$phase"
