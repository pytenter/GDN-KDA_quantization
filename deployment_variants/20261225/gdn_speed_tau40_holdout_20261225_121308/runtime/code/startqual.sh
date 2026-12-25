#!/bin/bash
set -euo pipefail
umask 077
R=$PWD
mkdir -p deploy
source "$(cat ops/origin)"/base.sh
cd "$R"
export X4="${PAPER4:-${W:-}}" O="${PAPER9:-${O:-}}"
[[ "$PY" -ef "$AB4_PY" && -x "$PY" ]]

export PREVIOUS="${PREVIOUS:?Set PREVIOUS to the private P2 run}"
for i in {1..90};do test -f checks/weights.ok && break; sleep 3;done;test -f checks/weights.ok
if [[ ! -f protocol.json ]]; then
 "$PY" -B code/build.py
 "$PY" -B code/freeze.py
else
 "$PY" -B -c 'import sys;sys.path.insert(0,"code");import audit;audit.check_files()'
fi
qual(){
 for m in 9B 4B; do
  for s in AR SD;do
   tag=qual$s$1
   echo "$(date -Is) $m $tag"
   if test ! -s "deploy/$m/out/$tag/complete.json";then
    bash code/engine.sh qual "$m" "$1" "$s" >"ops/$m-$tag-$(date +%s).log" 2>&1 || return 1
   fi
  done
 done
}
qual 0 & a=$!;qual 1 & b=$!
rc=0; wait "$a" || rc=1; wait "$b" || rc=1;echo "$rc" >ops/qual.rc;exit "$rc"
