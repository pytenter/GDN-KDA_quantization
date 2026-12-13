#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
name=${1:?attempt}
input=${2:?speed32 or aime30}
export GDN_VERIFY_ROUTE=${3:?extend or grouped}
unset GDN_VERIFY_CHECK GDN_FORK_FORCE
if [[ $# -ge 4 ]]; then export GDN_FORK_FORCE="$4"; fi
[[ "$name" =~ ^[a-z0-9-]+$ && ( "$GDN_VERIFY_ROUTE" == extend || "$GDN_VERIFY_ROUTE" == grouped ) ]]
case "$input" in
    speed32) batch=2 ;;
    aime30) batch=1 ;;
    *) exit 2 ;;
esac
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated GPU UUID}
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    name=$1 input=$2 batch=$3
    [[ ! -e "results/$name" && ! -e "ops/$name.exit" && ! -e "logs/$name.log" ]]
    memory=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$memory" -lt 256 ]]
    date -u +%FT%TZ > "ops/$name.start"
    set +e
    bash source/launch.sh "$input" "$batch" "results/$name" > "logs/$name.log" 2>&1
    result=$?
    set -e
    printf "%s\n" "$result" > "ops/$name.exit"
    date -u +%FT%TZ > "ops/$name.end"
    exit "$result"
' trace "$name" "$input" "$batch"
