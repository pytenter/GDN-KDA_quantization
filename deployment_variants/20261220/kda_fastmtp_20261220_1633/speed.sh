#!/usr/bin/env bash
source base.sh
test -s results/go_speed.json
"$PY" - <<'PY' > ops/speed-order
from runner import read
plan=read('results/go_speed.json')
assert plan['proceed']
a=plan['arms']
for rep in (1,2,3):
 for arm in a[rep-1:]+a[:rep-1]:print(rep,arm)
PY
while read -r REP arm; do
 export REP
 if test -s "raw/speed/$arm/$REP/complete.json";then continue;fi
 bash stage.sh "$arm" "speed-$arm-$REP-$1" B fixed-speed
done <ops/speed-order
"$PY" speed_table.py
