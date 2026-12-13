#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated RTX 4090 UUID}
export CUDA_VISIBLE_DEVICES="$MOTIVATION_GPU"
unset GDN_VERIFY_CHECK
mode=${1:?bench, short, or winner}
case "$mode" in
    bench) name=selection ;;
    short|winner)
        export GDN_TUNE_ROUTE=${2:?measured route}
        if [[ "$GDN_TUNE_ROUTE" =~ ^grouped-(2|4|8|16|32)$ ]]; then
            export GDN_VERIFY_ROUTE=grouped GDN_TUNE_SPLITS="${BASH_REMATCH[1]}"
        else
            [[ "$GDN_TUNE_ROUTE" == upstream-default || "$GDN_TUNE_ROUTE" == upstream-16 ]]
            export GDN_VERIFY_ROUTE=extend
        fi
        name=$mode
        [[ "$mode" != short ]] || name="short-$GDN_TUNE_ROUTE"
        ;;
    *) exit 2 ;;
esac
export GDN_TUNE_MODE=$mode
flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    name=$1 mode=$2
    [[ ! -e "results/$name" && ! -e "ops/$name.exit" ]]
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > "ops/$name.start"
    set +e
    case "$mode" in
        bench) bash source/launch-bench.sh "$PWD" ;;
        short) bash source/launch-short.sh "$GDN_TUNE_ROUTE" "results/$name" ;;
        winner)
            nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:3 \
                -o results/winner-nodes bash source/launch.sh aime30 1 "results/$name" ;;
    esac > "logs/$name.log" 2>&1
    result=$?
    set -e
    printf "%s\n" "$result" > "ops/$name.exit"
    date -u +%FT%TZ > "ops/$name.end"
    exit "$result"
' experiment "$name" "$mode"
