#!/bin/bash
set -euo pipefail
umask 077
R=$PWD
mkdir -p deploy
FIRST=$(cat ops/first)
exec 7>ops/repeat.lock
flock -n 7 || exit 70
stamp(){ printf '%s %s\n' "$(date -Is)" "$1"; }
trap 'rc=$?; echo "$rc" >ops/repeat.rc; stamp "exit $rc"' EXIT
if [[ -e DONE.json ]];then bash code/archive.sh;exit;fi
stamp 'WAIT_FIRST'
while [[ ! -f "$FIRST/ops/last.rc" ]] || tmux has-session -t '=x446main' 2>/dev/null;do
 if [[ ! -f "$FIRST/ops/last.rc" ]] && ! tmux has-session -t '=x446main' 2>/dev/null;then stamp 'first session absent';exit 80;fi
 sleep 12
done
(cd "$FIRST" && bash code/archive.sh)
stamp WEIGHTS
if [[ ! -e checks/weights.ok ]]; then bash ops/verify.sh >ops/weights.log 2>&1;fi
source "$(cat ops/origin)"/base.sh
cd "$R"
export PREVIOUS="${PREVIOUS:?Set PREVIOUS to the private P2 run}" X4=$W OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f protocol.json ]];then
 if [[ ! -d deploy/4B && ! -d deploy/9B ]];then "$PY" -B code/build.py;fi
 "$PY" -B code/freeze.py
fi
"$PY" -B ops/identity.py
stamp QUALIFY
qual(){
 for m in 9B 4B; do
  for s in AR SD;do
   tag=qual$s$1
   if [[ ! -s "deploy/$m/out/$tag/complete.json" ]];then
    stamp "$m $tag"
    bash code/engine.sh qual "$m" "$1" "$s" >"ops/$m-$tag-$(date +%s).log" 2>&1 || return 1
   fi
  done
 done
}
qual 0 & a=$!;qual 1 & b=$!
q=0; wait "$a" || q=1; wait "$b" || q=1;echo "$q" >ops/qual.rc;test "$q" = 0
"$PY" -B code/audit.py
stamp FORMAL
bash code/execute.sh >>ops/master.log 2>&1
bash code/archive.sh
stamp COMPARE
"$PY" -B ops/replicate.py "$FIRST"/public "$R"/public "$R"/comparison
stamp COMPLETE
