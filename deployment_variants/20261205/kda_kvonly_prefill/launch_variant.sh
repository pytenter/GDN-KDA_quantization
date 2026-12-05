#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd "${1:?isolated deployment root}" && pwd -P)
baseline=$(cd "${2:?original DIRECT_F run root}" && pwd -P)
: "${KDA_DEPLOY_ROOT:?}" "${KDA_RUNTIME:?}" "${SPEED_GPU:?}"
cd "$root"

run() {
    local label="$1" mode="$2" audit="$3" path="$root/$1" attempt
    mkdir "$path"
    cp -a "$root"/{source,launch.sh,fixed_prompts.json,prior_F_manifest.json,prompts.jsonl,dataset.json} "$path/"
    mkdir "$path/attempts"
    cp "$baseline/attempts/qual-F.current" "$path/attempts/"
    printf '%s %s start\n' "$(date -Is)" "$label"
    KVO_MODE="$mode" KVO_AUDIT="$audit" bash "$path/launch.sh" "$path" card_2 one DIRECT_F
    attempt=$(cat "$path/attempts/DIRECT_F.current")
    test "$(cat "$attempt/exit.code")" = 0
    printf '%s %s closed\n' "$(date -Is)" "$label"
}

run audit-original original 1
run audit-kvonly kvonly 1
"$KDA_RUNTIME/bin/python" "$root/audit_gate.py" "$root"
run formal-original original 0
run formal-kvonly kvonly 0
