#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=$(cd "${KDA_DEPLOY_ROOT:?admitted Ling deployment directory}" && pwd -P)
runner="${KDA_RUNTIME:?SGLang Python environment}/bin/python"
here=$(pwd -P)
export SPEED_GPU="${SPEED_GPU:?physical RTX 4090 UUID}"
exec 8>"$base/ops/gpu-check.lock"
flock -n 8
record_exit() {
    local status=$?
    printf '%s\n' "$status" > owner.exit.pending
    mv owner.exit.pending owner.exit
}
trap record_exit EXIT
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$SPEED_GPU"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$runner" -B source/freeze_inputs.py "$here" "${SPEED_PROMPT_ARCHIVE:?archived SPEED-Bench prompts.jsonl}" "$base/models/Ling-3.0-tiny"
run() {
    local phase="$1" block="$2" arm budget label current
    while IFS=$'\t' read -r arm budget; do
        test ! -f hold-experimental-sequence
        label="$block-$arm-$budget"
        current=""
        if [[ -f "attempts/$label.current" ]]; then current=$(cat "attempts/$label.current"); fi
        if [[ -n "$current" && -f "$current/complete.json" && -f "$current/exit.code" ]] &&
                [[ "$(cat "$current/exit.code")" == 0 ]]; then
            printf '%s REUSE %s\n' "$(date -Is)" "$label"
            continue
        fi
        printf '%s START %s\n' "$(date -Is)" "$label"
        bash launch.sh "$phase" "$arm" "jobs/$block-$arm.json" "$label" "$budget"
        printf '%s DONE %s\n' "$(date -Is)" "$label"
    done < "jobs/$block.tsv"
}
case "${1:-all}" in
    first-gate)
        read -r arm budget < jobs/qual.tsv
        bash launch.sh qual "$arm" "jobs/qual-$arm.json" "qual-$arm-$budget" "$budget"
        ;;
    all)
        run qual qual
        "$runner" -B source/qualify.py "$here"
        run formal round1
        run formal round2
        run formal round3
        ;;
    *) exit 2 ;;
esac
