#!/bin/bash
set -eu
cd "$(dirname "$0")"
hash=$(sha256sum frozen.sha256|cut -d' ' -f1)
for d in 0 1; do
 (set +e; task="speed32-qualify-$d-0"; test ! -e "$task.log" || exit 17
 bash run.sh "$task" "$d" qualify 0 "$hash" >"$task.log" 2>&1
 echo $? >"$task.rc") &
done
wait
