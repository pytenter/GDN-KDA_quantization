#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(cat ops/freeze.exit)" = 0
test -n "${MOTIVATION_GPU:?allocated RTX 4090 UUID}"
for phase in "$@"; do
    case "$phase" in qual|archived|development|test) ;; *) exit 2 ;; esac
    if [[ -f "ops/$phase.exit" ]] && [[ $(cat "ops/$phase.exit") = 0 ]] && [[ -s "results/$phase/complete.json" ]]; then
        continue
    fi
    flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
        set -euo pipefail
        phase=$1
        used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ "$used" -lt 256 ]]
        stamp=$(date -u +%Y%m%dT%H%M%SZ)
        date -u +%FT%TZ > "ops/$phase.start"
        rc=0
        bash source/launch_reader.sh "results/$phase" --phase "$phase" > "logs/$phase-$stamp.log" 2>&1 || rc=$?
        printf "%s\n" "$rc" > "ops/$phase.exit"
        date -u +%FT%TZ > "ops/$phase.end"
        exit "$rc"
    ' collect "$phase"
done
