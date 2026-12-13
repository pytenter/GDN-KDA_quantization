#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(cat ops/development.exit)" = 0
test "$(cat ops/cost.exit)" = 0
sha256sum -c ops/decision-freeze.sha256
python3 - <<'PY'
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
frozen=json.loads(Path("decision-freeze.json").read_text())
for f,key in (("added-test.json","independent_plan_sha256"),
              ("cost-models/manifest.json","fit_manifest_sha256"),("gpu-cost.json","profile_sha256")):
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==frozen[key],key
receipt=Path("ops/test-launch.json")
if not receipt.exists():
    temporary=receipt.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "frozen_on_server_at":datetime.now(timezone.utc).isoformat(),
        "decision_sha256":hashlib.sha256(Path("decision-freeze.json").read_bytes()).hexdigest(),
        "added_test_sha256":frozen["independent_plan_sha256"],
        "gpu_cost_sha256":frozen["profile_sha256"],
        "fit_manifest_sha256":frozen["fit_manifest_sha256"],
        "command":"bash source/collect_reader.sh test",
    })+"\n")
    temporary.replace(receipt)
else:
    assert json.loads(receipt.read_text())["decision_sha256"]==hashlib.sha256(Path("decision-freeze.json").read_bytes()).hexdigest()
PY
bash source/collect_reader.sh test
