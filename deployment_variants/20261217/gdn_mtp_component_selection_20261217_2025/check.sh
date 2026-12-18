#!/bin/bash
set -eu
umask 077
h=$(sha256sum frozen.sha256 |cut -d' ' -f1)
for m in qualify smoke; do
 t=speed32-$m-0-0
 rc=0
 bash run.sh "$t" 0 "$m" 0 "$h" >"$t.log" 2>&1 || rc=$?
 echo $rc >"$t.rc"
 test "$rc" = 0 || exit "$rc"
done
