#!/bin/bash
set -euo pipefail
umask 077
cd "$1"
src=$(realpath "$2")
exec 7>fit.lock
flock -n 7
for g in speed32 speed8;do
  while [ ! -s "$src/collect-$g.rc" ];do
    tmux has-session -t "=sel$(basename "$src")" || exit 7
    sleep 15
  done
  test "$(cat "$src/collect-$g.rc")" = 0
  test -s "$src/out/collect-$g/complete.json"
done
test ! -e trained
rc=0
bash fit.sh "$src" > fit.log 2>&1 || rc=$?
echo "$rc" > fit.tmp
mv fit.tmp fit.rc
exit "$rc"
