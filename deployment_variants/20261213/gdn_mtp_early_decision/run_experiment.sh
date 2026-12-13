#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_gpu.sh"
cd "$root"
sha256sum -c ops/decision-freeze.sha256
sha256sum -c ops/formal-source.sha256
test "$(cat ops/qualify.exit)" = 0
test "$(cat ops/overhead.exit)" = 0

declare -a stages=(
    timeline depth-16 depth-32 test
    online-primary-r0 ar-primary-r0
    ar-primary-r1 online-primary-r1 online-primary-r2 ar-primary-r2
    ar-confirmation-r0 online-confirmation-r0 online-confirmation-r1 ar-confirmation-r1
    ar-confirmation-r2 online-confirmation-r2
    wide-qualify wide-dloop
)

date -u +%FT%TZ > ops/formal.start
bad=0
for phase in "${stages[@]}"; do
    rc=0
    case "$phase" in
        depth-*) bash source/run_depth.sh "${phase#*-}" || rc=$? ;;
        test) bash source/collect_test_gpu.sh || rc=$? ;;
        *) bash source/run_online.sh "$phase" || rc=$? ;;
    esac
    printf "%s\t%s\n" "$phase" "$rc" >> ops/formal-progress.tsv
    if (( rc != 0 )); then
        bad=1
        if [[ ! -s "ops/$phase.exit" ]]; then
            printf "%s\n" "$rc" > "ops/$phase.exit"
        fi
    fi
done
date -u +%FT%TZ > ops/formal.end
printf "%s\n" "$bad" > ops/formal.exit
exit "$bad"
