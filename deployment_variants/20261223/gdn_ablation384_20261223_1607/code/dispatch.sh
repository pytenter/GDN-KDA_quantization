#!/bin/bash
# Run in detached tmux on the authorized deployment.
set -eu -o pipefail
umask 077
export ROOT=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$ROOT/ops/origin")"/base.sh
cd "$ROOT"
exec 7>ops/dispatch.lock
flock -n 7 || exit 73
if [ ! -s checks/sealed ]; then
 for d in 9B 4B;do sha256sum --quiet -c "$d/checksums"; done
 "$PY" -B code/verify384.py
 sha256sum 9B/checksums 4B/checksums checks/gate.json */plans/*.sha code/{start.sh,patch384.py,verify384.py,checkgpu384.py,setup384.py} plan/* >checks/.seal
 mv checks/.seal checks/sealed
fi
sha256sum --quiet -c checks/sealed
worker(){
 local i=$1 model r attempt
 exec 5>"ops/dispatch$i.lock"
 flock -n 5 || exit 73
 for model in 9B 4B;do
  if [ -e "$model/out/formal$i/complete.json" ]; then continue; fi
  for attempt in 1 2 3;do
   if bash code/start.sh "$model" "$i" formal;then break;else r=$?;fi
   if compgen -G "$model/out/formal$i/*.divergence.json" >/dev/null; then return 91;fi
   if [ "$attempt" -ge 3 ];then return "$r";fi
   sleep 35
  done
  test -e "$model/out/formal$i/complete.json" || return 74
 done
}
worker 0 & a=$!; worker 1 & b=$!
r=0
wait "$a" || r=$?
wait "$b" || r=$?
[ "$r" = 0 ] || exit "$r"
"$PY" -B code/export384.py
touch ops/done
