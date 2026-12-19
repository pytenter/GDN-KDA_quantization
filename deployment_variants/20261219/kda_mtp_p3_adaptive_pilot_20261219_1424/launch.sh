#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source private/env
export CUDA_VISIBLE_DEVICES= P2_NUMERIC=aligned PYTHONDONTWRITEBYTECODE=1
exec 7>ops/queue.lock
flock -n 7
id=$(date -u +%Y%m%dT%H%M%SZ)
note(){ printf "%s %s\n" "$(date -u +%FT%TZ)" "$*" >>ops/queue.log; }
trap 'r=$?; note "queue $id exit $r"; echo "$r" >"ops/queue.$id.rc"' EXIT
unit(){
 local tag="$1" block="$2";shift 2
 if [[ "$block" == A1 ]];then export P26_ROUTE=ar P26_SPLITS=0;else export P26_ROUTE=new P26_SPLITS=16;fi
 note "begin $tag $block $*"
 bash src/single.sh "$tag" "$block" "$@"
 test "$(cat "ops/$tag/exit.rc")" = 0
 note "done $tag"
}
if [[ ! -e frozen/gate.json ]];then
 if [[ $# -eq 0 ]];then tag=gate-$id;unit "$tag" B gate;else tag=$1;fi
 "$PY" src/plan.py seal "$tag"
fi
"$PY" src/plan.py remaining >"ops/panel.$id"
while read -r block start end;do
 unit "live-$id-$start" "$block" formal "$start" "$end"
done <"ops/panel.$id"
"$PY" src/plan.py remaining >"ops/check.$id"
test ! -s "ops/check.$id"
note 'validated all 384'
if [[ ! -e frozen/diag.ok ]];then
 unit "diag-$id" B diag
 test "$(find ops -path 'ops/diag*/*.ok' | wc -l)" -ge 32
 echo "$id" > frozen/diag.ok
fi
note 'diagnostic complete'
if [[ -f src/export.py ]];then "$PY" src/export.py;fi
if [[ -f src/report.py ]];then "$PY" src/report.py results frozen;fi
