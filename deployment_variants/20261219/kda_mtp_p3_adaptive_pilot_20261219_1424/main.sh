#!/usr/bin/env bash
# Run inside the isolated experiment directory only.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 P2_NUMERIC=aligned P26_ROUTE=new P26_SPLITS=16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec 6>ops/main.lock
flock -n 6
id=$(date -u +%Y%m%dT%H%M%SZ)
trap 'rc=$?; echo "$rc" >"ops/main.$id.rc"' EXIT
if [[ ! -f results/models.json ]];then
 "$PY" src/train.py
fi
if [[ ! -f frozen/panel.csv ]];then "$PY" src/plan.py plan;fi
if [[ ! -f frozen/trained.json ]];then
 mkdir -p pilot private/extra
 for file in training.json models.json predictions.csv costs.csv oof_actions.csv; do
  [[ -f pilot/$file ]] || cp results/"$file" pilot/
 done
 if [[ ! -f private/extra.json ]];then "$PY" src/train_input.py;fi
 if [[ $(find private/extra -type f -name '*.json'|wc -l) -lt 128 ]];then
  bash src/single.sh "collect-$id" B collect
 fi
 "$PY" src/extra.py
 "$PY" src/train.py --extra
 "$PY" - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
p=Path('results')
d=json.loads((p/'training.json').read_text())
assert d['extra'] and d['model_sha256']==sha256((p/'models.json').read_bytes()).hexdigest()
Path('frozen/trained.json').write_text(json.dumps(d))
PY
fi
bash launch.sh "$@"
