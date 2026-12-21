#!/usr/bin/env bash
source runtime.sh
exec 7>ops/fetch.lock
flock -n 7
for m in D B C;do
 rc=0
 nice -n 15 "$PY" -uB range_mtp.py "$m" >"ops/$m.fetch.log" 2>&1 || rc=$?
 printf '%s\n' "$rc" >"ops/$m.fetch.rc"
done
