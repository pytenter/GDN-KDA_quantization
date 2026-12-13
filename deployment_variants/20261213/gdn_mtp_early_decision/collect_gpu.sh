#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_gpu.sh"
cd "$root"
test "$(cat ops/freeze.exit)" = 0
sha256sum -c ops/collection.sha256
for phase in "$@"; do
    case "$phase" in
        qual|revisit) ;;
        test) sha256sum -c ops/decision-freeze.sha256 ;;
        *) exit 2 ;;
    esac
    if [[ -s "ops/$phase.exit" ]] && [[ $(cat "ops/$phase.exit") == 0 ]] && [[ -s "results/$phase/complete.json" ]]; then
        continue
    fi
    flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
        set -euo pipefail
        task=$1
        used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ "$used" -lt 256 ]]
        date -u +%FT%TZ > "ops/$task.start"
        rc=0
        "${GDN_BENCH_PYTHON:-python3}" -B -u source/collect_early.py \
            "results/$task" --phase "$task" > "logs/$task.log" 2>&1 || rc=$?
        printf "%s\n" "$rc" > "ops/$task.exit"
        date -u +%FT%TZ > "ops/$task.end"
        exit "$rc"
    ' capture "$phase"
done
