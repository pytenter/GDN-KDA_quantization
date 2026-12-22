#!/bin/bash
set -euo pipefail
umask 077
cd "$W"
exec 8>ops/export.lock
flock -n 8 || exit 73
until test -s COMPLETE.json;do
 if ! tmux has-session -t =q32super 2>/dev/null && ! test -s COMPLETE.json;then echo "supervisor exited, check ops logs"; exit 74;fi
 sleep 15
done
while tmux has-session -t =q32progress 2>/dev/null;do sleep 4;done
"$PY" -Bu export32.py
(cd release; sha256sum -- *.csv *.gz *.json *.jsonl > CHECKSUMS.sha256; sha256sum -c --quiet CHECKSUMS.sha256)
echo "completed export"
