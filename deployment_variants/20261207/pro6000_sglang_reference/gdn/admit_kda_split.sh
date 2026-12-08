#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
base=$(cd ../.. && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin:$PATH"
exec 10>>"$root/kda-split-admission.lock"
flock -n 10
for p in fp lq; do
    pilot="$root/qualification/kda-fast-$p-B-b1"
    while [ ! -f "$pilot/exit.code" ]; do
        ps -p 26384 -o args= | grep -q 'kda-fast-' || exit 2
        sleep 15
    done
    test "$(cat "$pilot/exit.code")" = 0
    test -s "$pilot/kda-target-split.txt"
    pointer="$root/qualification/kda-nextn/$p-b1-recovered-split"
    if [ ! -e "$pointer" ]; then
        ln -s "$pilot" "$pointer"
    fi
done
for p in fp lq; do
    qualified="$root/qualification/kda-nextn/$p-b2-recovered-split"
    if [ ! -e "$qualified" ]; then
        PRO_KDA_VERIFY_FAST=1 PRO_TRACE_VERIFY=1 bash source/point.sh kda "$p" B 2 qual 40 32K 0 \
            "$root/qualification/paired-b2.json" "$qualified" 0
    fi
    test "$(cat "$qualified/exit.code")" = 0
    test -s "$qualified/kda-target-split.txt"
done
python source/drive.py qual-report
python - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
path=Path("results/qualifications.json")
rows=json.loads(path.read_bytes())
backend="batched split-KV full-history MLA"
for p in ("fp","lq"):
    key=f"kda/{p}/B/0"
    cert=rows[key]
    assert cert["pass_"] and cert["target_attention_verify"]==backend, (key,cert)
manifest=Path("inputs/kda-verify-backend.json")
temporary=manifest.with_suffix(".tmp")
temporary.write_text(json.dumps(dict(backend=backend, model="Ling-3.0-tiny",qualification_batches=[1,2],
    original_target_history_retained=True,depth=4,top_k=1,
    source_sha256=sha256(Path("source/kda_target_split.py").read_bytes()).hexdigest(),
    qualification_sha256=sha256(path.read_bytes()).hexdigest()),indent=2)+"\n")
temporary.replace(manifest)
print("KDA full-history split verifier is admitted",flush=True)
PY
python -u source/drive.py baseline --model kda
python source/summarize.py "$root"
