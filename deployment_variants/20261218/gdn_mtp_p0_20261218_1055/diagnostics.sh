#!/bin/bash
# Explicit serial stages per physical card. Diagnostic failures never count as samples.
set -eu
umask 077
d=$1;prev=$2;shift 2
wait_rc(){
 while ! test -s "$1/driver.rc";do sleep 10;done
 echo "closed $1 rc=$(cat "$1/driver.rc")"
 sleep 5
}
wait_rc "$prev"
for arm in "$@";do
 IFS=: read -r name fix tasks <<< "$arm"
 if [[ "$tasks" == both ]];then jobs="x a";else jobs=$tasks;fi
 bash tools/start.sh "$name" "$d" "$fix" diag $jobs
 wait_rc "$name"
 if [[ "$jobs" != a && -s "$name/out/x/complete.json" ]];then
  python3 -B tools/summarize_diag.py "$name" >"$name/check.log"
 fi
done
