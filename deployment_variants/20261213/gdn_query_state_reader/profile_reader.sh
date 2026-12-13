#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    test "$(cat ops/development.exit)" = 0
    [[ "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256 ]]
    sha256sum -c ops/profile-source.sha256
    date -u +%FT%TZ > ops/cost-trace.start
    rc=0
    READER_PROFILE_FIXTURE=1 bash source/launch_profile.sh results/cost-trace --phase qual > logs/cost-trace.log 2>&1 || rc=$?
    printf "%s\n" "$rc" > ops/cost-trace.exit
    date -u +%FT%TZ > ops/cost-trace.end
    exit "$rc"
'
