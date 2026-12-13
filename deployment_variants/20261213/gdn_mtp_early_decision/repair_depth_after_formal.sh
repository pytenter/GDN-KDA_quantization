#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_gpu.sh"
cd "$root"
sha256sum -c ops/depth-repair-source.sha256
while [[ ! -s ops/formal.exit ]]; do
    sleep 15
done
date -u +%FT%TZ > ops/depth-repair.start
overall=0
for ring in 16 32; do
    phase=depth-$ring
    if [[ -s "ops/$phase.exit" ]] && [[ $(cat "ops/$phase.exit") == 0 ]] &&
        [[ -s "results/$phase/complete.json" ]]; then
        continue
    fi
    previous="attempts/$phase-first-published-prefix"
    mkdir -p "$previous"
    if [[ -d "results/$phase" && ! -e "$previous/results" ]]; then
        mv "results/$phase" "$previous/results"
    fi
    for path in ops/"$phase".* "logs/$phase.log"; do
        if [[ -f "$path" && ! -e "$previous/$(basename "$path")" ]]; then
            mv "$path" "$previous/"
        fi
    done
    rc=0
    flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
        set -euo pipefail
        phase=$1
        ring=$2
        used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ "$used" -lt 256 ]]
        date -u +%FT%TZ > "ops/$phase.start"
        export PYTHONPATH="$MOTIVATION_ROOT/source:$PYTHONPATH"
        "${GDN_BENCH_PYTHON:-python3}" -B -u source/repair/deep_probe.py \
            "results/$phase" --ring "$ring" > "logs/$phase.log" 2>&1
    ' repair "$phase" "$ring" || rc=$?
    printf "%s\n" "$rc" > "ops/$phase.exit"
    date -u +%FT%TZ > "ops/$phase.end"
    if (( rc != 0 )); then
        overall=$rc
    fi
done
date -u +%FT%TZ > ops/depth-repair.end
printf "%s\n" "$overall" > ops/depth-repair.exit
exit "$overall"
