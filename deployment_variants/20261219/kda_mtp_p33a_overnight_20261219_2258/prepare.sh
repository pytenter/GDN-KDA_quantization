#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
A=$(realpath "$1")
B=$(realpath "$2")
test "$(dirname "$A")" = "$(dirname "$PWD")" && test "$(dirname "$B")" = "$(dirname "$PWD")"
mkdir ops frozen cache private raw
for f in env weights.rc weights.sha checks.log inputs.json;do cmp "$A/private/$f" "$B/private/$f";cp -p "$A/private/$f" private/;done
ln -s "$A/private/reference" private/reference
ln -s "$A/raw" private/scan
ln -s "$B/ops/finalo01" private/parent
for f in anchors.json short.json assets.json inputs.csv models.json;do cmp "results/$f" "$A/results/$f";cmp "results/$f" "$B/results/$f";done
cmp results/short.json "$A/frozen/short.json"
cmp parent.sha "$B/ops/finalo01/source.sha"
(cd "$B"; sha256sum -c ops/finalo01/source.sha > /dev/null)
cp results/short.json frozen/short.json
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
sha256sum "$P2_DRAFT/model-mtp.safetensors" "$P2_DRAFT/config.json" |cut -d' ' -f1 >frozen/mtp.sha
(cd "$P2_TARGET";sha256sum -c "$OLDPWD/private/weights.sha") >ops/weights.log
test "$(grep -c ': OK$' ops/weights.log)" = 42
"$PY" - <<'PY'
from src.shared import *
import array
import hashlib
q=read('private/inputs.json')
t=rows('results/inputs.csv')
assert len(t)==len(q)==32
for x in t:
 if x["group"]!="speed32": continue
 k=x['key']
 ref=read('private/reference/r1-'+k+'-A1.json')
 f=Path('private/scan')/('scan-'+k+'.json')
 assert sha(f)==read(f.with_suffix('.sha'))['sha']
 r=read(f)
 assert x['ling_sha256']==ref['input_sha']==r['input_sha']==hashlib.sha256(array.array('I',q[k]).tobytes()).hexdigest()
 assert r['ids']==ref['ids'] and r['finish']==ref['finish'] and len(r['ids'])==read('results/anchors.json')[k]['n']
print("16 paired Ling inputs, A1 and P3.2a fixed-3 trajectories verified")
PY
D=$(realpath "$3")
(cd "$D";sha256sum -c "$OLDPWD/p32d.sha" >/dev/null)
ln -s "$D" private/p32d
cmp "$D"/frozen/mtp.sha frozen/mtp.sha
test "$(nvidia-smi -i "$P2_GPU_UUID" --query-gpu=name --format=csv,noheader)" = "NVIDIA GeForce RTX 4090"
printf 'Verified\n' > frozen/ready
