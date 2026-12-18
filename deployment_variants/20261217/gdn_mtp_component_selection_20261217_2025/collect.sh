#!/bin/bash
umask 077
set -eu
exec 7>agent.lock
flock -n 7
h=$(sha256sum frozen.sha256|cut -d' ' -f1)
for task in collect-speed32 collect-speed8; do
  test ! -s "$task.rc" || { [ "$(cat "$task.rc")" != 0 ] || continue; }
  rc=0
  bash run.sh "$task" 1 collect 0 "$h" >>"$task.log" 2>&1 || rc=$?
  echo "$rc" > "$task.rc.tmp"; mv "$task.rc.tmp" "$task.rc"
  test "$rc" = 0 || exit "$rc"
done
