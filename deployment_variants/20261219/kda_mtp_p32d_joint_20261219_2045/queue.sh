#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
exec 7>ops/p32d.queue.lock;flock -n 7
trap 'rc=$?; echo "exit=$rc $(date -u)"' EXIT
finish() {
 local tag=$1 phase=$2
 while ! test -s "ops/$tag.rc";do sleep 8;done
 test "$(cat "ops/$tag.rc")" = 0
 test "$(cat "ops/$tag/exit.rc")" = 0
 "$PY" -B gate.py "$phase" "$tag"
}
finish "$1" replay
if ! test -e "ops/$2";then bash start.sh "$2" 32K;fi
finish "$2" 32K
if "$PY" -c 'import json,sys; sys.exit(0 if json.load(open("results/32K_gate.json"))["activate_8K"] is True else 1)';then
 if ! test -e "ops/$3";then bash start.sh "$3" 8K;fi
 finish "$3" 8K
else
 echo '8K NOT TRIGGERED'
fi
