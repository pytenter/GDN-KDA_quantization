#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated GPU UUID}
export STATE_ONLINE=1
tuning=${1:?fold-wise calibration JSON}

run() {
    local mode=$1
    local repeat=$2
    local name=$3
    shift 3
    local rc=0
    if [[ -f "ops/$name.exit" ]] && [[ "$(cat "ops/$name.exit")" = 0 ]] && [[ -f "results/$name/complete.json" ]]; then
        return
    fi
    local clock
    clock=$(date -u +%Y%m%dT%H%M%SZ)
    date -u +%FT%TZ > "ops/$name.start"
    flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
        set -euo pipefail
        used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ "$used" -lt 256 ]]
        exec bash source/launch.sh "$@"
    ' bench "results/$name" --method "$mode" --repeat "$repeat" --tuning "$tuning" "$@" \
        > "logs/$name-$clock.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "ops/$name.exit"
    date -u +%FT%TZ > "ops/$name.end"
    return "$rc"
}

run switch-check 0 switch-check --diagnostic
for method in fixed5 hibana svip; do
    run "$method" 0 "diag-$method" --diagnostic || true
done
for repeat in 0 1 2; do
    case "$repeat" in
        0) order=(fixed5 hibana svip) ;;
        1) order=(svip fixed5 hibana) ;;
        2) order=(hibana svip fixed5) ;;
    esac
    for method in "${order[@]}"; do
        if [[ "$(cat "ops/diag-$method.exit")" = 0 ]]; then
            run "$method" "$repeat" "$method-r$repeat" || true
        fi
    done
done
date -u +%FT%TZ > ops/online.end
