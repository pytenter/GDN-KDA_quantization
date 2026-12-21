#!/usr/bin/env bash
# One-time recovery of the first attempt. Only in a new private P4.3 directory.
set -euo pipefail
source env4.sh
test -e ops/sum.rc && test "$(cat ops/sum.rc)" = 0
test -e cal/closed.json
test ! -e rev1/price
flock -n ops/driver.lock true
test ! -e ops/gpu_done.json
for stage in price panel gateB naturalA naturalB;do mv "$stage" "rev1/$stage"; done
mv bundle rev1/bundle
mkdir bundle
cp -p rev1/bundle/*-*.json bundle/
cp -p public/prior.json public/price*.csv rev1/
for name in ops/price.json ops/panel.json ops/gateB.json;do if test -f "$name";then mv "$name" rev1/;fi;done
"$PY" -B prepare.py price panel gateB naturalA naturalB
"$PY" -B - <<'PY'
from lib4 import *
for s in ('panel','gateB','naturalA','naturalB'):assert not list((D/'rev1'/s/'receipts').glob('*.json'))
assert all(sealed('cal',p.stem) for p in paths('cal'))
put('ops/revision.json',dict(when=time.time(),reason='SGLang global mean override changed D2 input 31. Explicit FP32 sum/15 in decision graph.',prior=sha('rev1/device43.py'),current=sha('device43.py'),invalidated=['price','panel','gateB'],reused=['cal'],source={s:sha(D/s/'sources.json') for s in ['price','cal','panel','gateB','naturalA','naturalB']}))
PY
bash run.sh resume
