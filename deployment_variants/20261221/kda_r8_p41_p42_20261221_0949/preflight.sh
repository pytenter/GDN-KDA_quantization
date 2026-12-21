#!/bin/bash
source env4.sh
mkdir -p pre/{private,results} draft ops logs code
ln -sfn "$Y/fixed" pre/fixed
(
 set -e
 cd pre
 "$PY" -B "$Y/materialize.py" 
 "$PY" - <<'PY'
import json,os
from pathlib import Path
y=Path(os.environ['Y'])
for f in ['inputs','extra']:
 assert json.loads((y/f'private/{f}.json').read_bytes())==json.loads(Path(f'private/{f}.json').read_bytes())
assert json.loads(Path('results/isolation.json').read_bytes())['normalized_unique']==256
PY
) >pre/isolation.log 2>&1 &
id1=$!
(awk -F, 'NR>1{gsub(/\r/,"",$2);print $2"  "$1}' "$AZ/fixed/weights.csv" >pre/checks.sha
 cd "$P2_TARGET";sha256sum -c "$E4/pre/checks.sha" >"$E4/pre/checks.log"
 test "$(grep -c ': OK$' "$E4/pre/checks.log")" = 42) &
id2=$!
for f in "$AZ/models/$QHEAD"/*; do
  n=$(basename "$f")
  if [[ "$n" == model-mtp.safetensors ]]; then f="$R8";fi
  ln -sfn "$(readlink -f "$f")" "draft/$n"
done
sha256sum "$R8" >pre/weight.sha
test "$(cut -d' ' -f1 pre/weight.sha)" = 662eb90fd74764784f0a84e5d3873b9dc71ccb8c3e4578af94bc0722188da3e5
wait "$id2"
echo 0 >pre/weights.rc
wait "$id1"
echo done >pre/pass
