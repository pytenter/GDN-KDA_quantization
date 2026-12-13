#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_gpu.sh"
cd "$root"

phase=${1:?phase}
shift
args=("$@")
case "$phase" in
    qualify|overhead|timeline|wide-qualify|wide-dloop) suite=$phase ;;
    online-primary-r[012]|online-confirmation-r[012]|ar-primary-r[012]|ar-confirmation-r[012])
        suite=${phase%%-*}
        panel=${phase#*-}
        args+=(--panel "${panel%-*}" --repeat "${phase##*r}")
        ;;
    *) exit 2 ;;
esac

if [[ -s "ops/$phase.exit" ]] && [[ $(cat "ops/$phase.exit") == 0 ]] &&
    [[ -s "results/$phase/complete.json" ]]; then
    exit 0
fi
if [[ "$suite" == overhead && -s controller-profile.json ]]; then
    args+=(--tuning controller-profile.json)
elif [[ "$suite" == ar || "$suite" == online || "$suite" == timeline || "$suite" == wide-* ]]; then
    sha256sum -c ops/decision-freeze.sha256
    sha256sum --quiet -c ops/formal-source.sha256
    args+=(--tuning decision.json)
fi
if [[ "$suite" == wide-dloop ]]; then
    test "$(cat ops/wide-qualify.exit)" = 0
fi

exec flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    phase=$1
    suite=$2
    shift 2
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > "ops/$phase.start"
    nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=name,uuid,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used \
        --format=csv > "ops/$phase.gpu-start.csv"
    command=("${GDN_BENCH_PYTHON:-python3}" -B -u source/online_early.py
             "results/$phase" --suite "$suite" "$@")
    if [[ "$suite" == timeline ]]; then
        command=(/usr/local/cuda/bin/nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
            --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:10
            --force-overwrite=true -o "results/$phase/nsys" "${command[@]}")
    fi
    set +e
    "${command[@]}" > "logs/$phase.log" 2>&1
    rc=$?
    set -e
    if [[ "$suite" == timeline && "$rc" == 0 ]]; then
        for report in "results/$phase/"*.nsys-rep; do
            if [[ -f "$report" ]]; then
                /usr/local/cuda/bin/nsys export --type sqlite --force-overwrite=true \
                    -o "${report%.nsys-rep}.sqlite" "$report" >> "logs/$phase.log" 2>&1 || true
            fi
        done
    fi
    printf "%s\n" "$rc" > "ops/$phase.exit"
    date -u +%FT%TZ > "ops/$phase.end"
    nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=name,uuid,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used \
        --format=csv > "ops/$phase.gpu-end.csv"
    exit "$rc"
' online "$phase" "$suite" "${args[@]}"
