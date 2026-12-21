#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
exec 7>ops/activate.lock
flock -n 7
test ! -f frozen/live.sha
while true;do
 n=$(find raw/train -maxdepth 1 -name '*.json'|wc -l)
 date -u;echo "collected=$n"
 for i in 0 1; do
  if [ -f ops/collect1g$i.rc ];then test "$(cat ops/collect1g$i.rc)" = 0;fi
 done
 if [ -f ops/collect1g0.rc ] && [ -f ops/collect1g1.rc ];then break;fi
 sleep 60
done
test "$n" = 128
test -f ops/collect1g0/pass.json
test -f ops/collect1g1/pass.json
sha256sum -c frozen/collection.sha
(cd candidate && sha256sum -c ready.sha)
mv src private/src-collect
mv candidate/src src
cp -p candidate/{fit.sh,orchestrate.py,pipeline.sh,selftest.py} .
cp candidate/ready.sha frozen/live.sha
sha256sum -c frozen/live.sha
exec bash pipeline.sh all
