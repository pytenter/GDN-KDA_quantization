#!/usr/bin/env bash
set -euo pipefail
umask 077
U=$(cd "$(dirname "$0")" && pwd)
D=$(dirname "$U")
cd "$U"
gpu=$1
[[ "$gpu" == 0 || "$gpu" == 1 ]]
exec 7>"ops/gpu$gpu.driver.lock"
flock -n 7
MOTIVATION_GPU=$(PYTHONPATH="$D/source" "${GDN_BENCH_PYTHON:?}" -B next/dualbind.py id "$gpu")
export MOTIVATION_GPU EXT_GPU_UUID="$MOTIVATION_GPU"
source "$D/source/env_gpu.sh"
export PYTHONPATH="$U/next:$D/source:$PYTHONPATH" EXT_PROFILE=0 SMOKE=0 MPLBACKEND=Agg
export TRITON_CACHE_DIR="$U/cache/gpu$gpu/triton" FLASHINFER_WORKSPACE_BASE="$U/cache/gpu$gpu"
mkdir -p "$TRITON_CACHE_DIR"
stamp(){ date -u +%Y%m%dT%H%M%SZ; }
note(){ echo "$(stamp) $*" | tee -a "ops/gpu$gpu.progress"; }
trap 'rc=$?; note "driver exit=$rc line=$LINENO"; echo "$rc" >"ops/gpu$gpu.exit"' EXIT
function frozen {
    (cd "$D"; sha256sum -c --quiet ops/frozen.sha256)
    sha256sum -c --quiet ops/dual.sha256
}
function audit {
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$python" -B next/audit_extended.py stage . "results/$1" | tee "checks/$1.audit"
    grep -qx "checked $2" "checks/$1.audit"
}
function runpart {
    local name=$1 suite=$2 cap=$3 rep=$4 count=$5 log="logs/$1-$(stamp).log" rc=0
    frozen
    if [[ -s ops/$name.exit && $(cat "ops/$name.exit") == 0 ]]; then
        audit "$name" "$count"
        note "retained $name $count"
        return
    fi
    test ! -L "results/$name"
    if [[ -e "results/$name/complete.json" ]]; then
        test "$(cat "ops/$name.process")" = 0
    else
        test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$MOTIVATION_GPU"
        test "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
        nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=name,uuid,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv > "$log.start.csv"
        cmd=("$python" -B -u next/online_extended.py "results/$name" --suite "$suite" --repeat "$rep" --tuning "fit/k$cap/controller.json")
        printf '%q ' "${cmd[@]}" > "$log.cmd"
        note "start $name $count $log"
        "${cmd[@]}" > "$log" 2>&1 || rc=$?
        echo "$rc" > "ops/$name.process"
        note "exit $name $rc"
        if ((rc)); then return "$rc"; fi
    fi
    audit "$name" "$count"
    echo 0 >"ops/$name.exit"
    note "verified $name $count"
}
frozen
"$python" -B next/dualbind.py "$gpu" >"ops/gpu$gpu.queue"
test "$(wc -l <"ops/gpu$gpu.queue")" -eq "$((gpu==0 ? 8 : 6))"
exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-$MOTIVATION_GPU.lock"
flock -n 9
note "exclusive lock acquired"
while read -r name suite cap rep count; do
    runpart "$name" "$suite" "$cap" "$rep" "$count" </dev/null
done < "ops/gpu$gpu.queue"
date -u +%FT%TZ > "ops/gpu$gpu.done"
