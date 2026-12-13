#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
name=${1:?case name}
export GDN_VERIFY_ROUTE=${2:?extend or grouped}
mode=${3:?throughput, profile, clean, poison, or positions}
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated GPU UUID}
export GDN_VERIFY_REFERENCE="$root/ops/fixed-output-reference.json"
unset GDN_VERIFY_CHECK
input=speed32
batch=2
entry=run-pair.sh
args=()
case "$mode" in
    throughput) ;;
    profile) args+=(--profile) ;;
    clean|poison) export GDN_VERIFY_CHECK="$mode" ;;
    positions)
        input=aime30
        batch=1
        entry=run-positions.sh
        export GDN_STUDY_MODE=positions
        ;;
    *) exit 2 ;;
esac
[[ "$name" =~ ^[a-z0-9-]+$ && ( "$GDN_VERIFY_ROUTE" == extend || "$GDN_VERIFY_ROUTE" == grouped ) ]]
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    name=$1 entry=$2 input=$3 batch=$4
    shift 4
    [[ ! -e "results/$name" && ! -e "ops/$name.exit" && ! -e "logs/$name.log" ]]
    memory=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$memory" -lt 256 ]]
    date -u +%FT%TZ > "ops/$name.start"
    set +e
    bash "source/$entry" "$input" "$batch" "results/$name" "$@" >"logs/$name.log" 2>&1
    result=$?
    set -e
    printf "%s\n" "$result" > "ops/$name.exit"
    date -u +%FT%TZ > "ops/$name.end"
    exit "$result"
' replay-verify "$name" "$entry" "$input" "$batch" "${args[@]}"
