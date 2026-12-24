#!/bin/bash
set -eu -o pipefail
umask 077
cd "$(dirname "$0")"/..
test -s DONE.json
test "$(cat ops/last.rc)" = 0
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib
assert json.loads(Path('status.json').read_text())['state']=='DONE'
for f,h in json.loads(Path('DONE.json').read_text()).items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
print('DONE receipt verified')
PY
(cd public && sha256sum -c --quiet CHECKSUMS.sha256)
