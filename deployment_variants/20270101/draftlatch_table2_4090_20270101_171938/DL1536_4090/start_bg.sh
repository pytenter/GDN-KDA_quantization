#!/usr/bin/env bash
# Use in the private execution environment, without a terminal multiplexer.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
cfg="$1"
[[ "$cfg" = /* && -f "$cfg" ]]
sha256sum --quiet -c SHA256SUMS
base=$(dirname "$cfg")
[[ "$base" != "$PWD" && -w "$base" ]]
exec 9>>"$base/driver.lock"
flock -n 9 || { echo "Driver already active";exit 1; }
log=$(mktemp "$base/driver.XXXXXXXX.log")
nohup setsid bash -c '
    set +e
    bash run_all.sh "$1"
    code=$?
    printf "%s\n" "$code" > "$2.exit"
    exit "$code"
' dl1536-driver "$cfg" "$log" >>"$log" 2>&1 </dev/null &
printf 'PID=%s\nLOG=%s\nEXIT_FILE=%s.exit\n' "$!" "$log" "$log"
