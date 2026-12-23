#!/bin/bash
set -euo pipefail
source ./base.sh
exec 6>ops/train.lock
flock -n 6 || exit 72
cd collect
sha256sum --quiet -c frozen.sha256
launch() {
 local g=$2 i=$1 rc=0 t=$(date +%s)
 if [[ -f collect-$g.rc ]] && [[ "$(cat collect-$g.rc)" == 0 ]] && [[ -s out/collect-$g/complete.json ]]; then return;fi
 date -u +"%s collect $g" >>../ops/train.times
 bash execute.sh "$i" collect-$g collect 192 config.json >ops/"$g.$t".log 2>&1 || rc=$?
 echo "$rc" >collect-$g.rc
 date -u +"%s finish $g $rc" >>../ops/train.times
 return "$rc"
}
launch 0 speed8 & p0=$!
launch 1 speed32 & p1=$!
r=0; wait "$p0" || r=$?;wait "$p1" || r=$?
test "$r" = 0
cd ../fit
if test ! -s trained/summary.json;then
 date -u +"%s fit" >>../ops/train.times
 bash fit.sh "$W/collect" >fit.$(date +%s).log 2>&1
 date -u +"%s fit-done" >>../ops/train.times
fi
test -s trained/summary.json
echo TRAINED
