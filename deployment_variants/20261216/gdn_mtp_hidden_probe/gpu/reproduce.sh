#!/bin/bash
# Run with bash on a host with the original frozen read-only runtime assets.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
assets=${V3_ROOT:?set to the frozen Utility V3 runtime directory}
dest=${DEST:?new empty directory}
input=${INPUT:?extracted input directory}
test ! -e "$dest"
mkdir -m700 "$dest"; cd "$dest"
mkdir src logs ops cache
for x in models previous runtime inputs old input-tokens.json revisit.json;do ln -s "$assets/$x" "$x";done
cp "$assets/ops/hardware.csv" ops/
cp "$here"/base/*.py "$here"/base/*.sh src/
cp "$here"/{probe,paired_deep,phase,extract,shadow,cost_probe,paired_shadow}.py src/
cp "$here"/{runprobe,runcost}.sh src/
cp "$input"/{qualification,cases}.json .
python3 src/extract.py
# Use the archived snapshot from the original replay, never a newly collected one.
python3 - <<'SNAPSHOTS'
import json
from pathlib import Path
records = json.loads(Path("links/records.json").read_bytes())
keys = [s["prefix_sha256"] for p in json.loads(Path("cases.json").read_bytes()) for s in p["samples"]]
if len(keys) != len(set(keys)) or set(records) != set(keys):
    raise ValueError("Missing or duplicate prefix records")
signatures = {k: records[k]["raw"]["snapshot"] for k in keys}
Path("old_sigs.json").write_text(json.dumps(signatures))
SNAPSHOTS
cp "$here/plain.py" src/deep_probe.py
bash src/runprobe.sh qa qualification.json 0 > logs/qa 2>&1
cp "$here/deep_probe.py" src/
bash src/runprobe.sh qb qualification.json 1 > logs/qb 2>&1
test -s qb/complete.json
echo 'Copy qa, qb and links to a separate local input directory. Refit before running the controller.'
