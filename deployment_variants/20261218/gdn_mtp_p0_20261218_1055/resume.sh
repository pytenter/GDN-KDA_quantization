#!/bin/bash
# Called from a frozen run directory. Valid complete tasks are never repeated.
set -euo pipefail
d=$1
sha256sum --quiet -c frozen.sha256
mapfile -t left < <(python3 - <<'PY'
import json,pathlib
for t,job in json.load(open('tasks.json')).items():
 q=pathlib.Path('out')/t/'complete.json'
 if not q.is_file():print(t)
PY
)
if (( ${#left[@]} ));then bash queue.sh "$d" "${left[@]}";fi
