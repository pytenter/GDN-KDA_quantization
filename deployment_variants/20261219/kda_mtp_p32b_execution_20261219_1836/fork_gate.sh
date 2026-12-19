#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source private/env
while ! test -e "ops/$1.rc";do sleep 8;done
test "$(cat "ops/$1.rc")" = 0
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
"$PY" gate.py "$1"
if "$PY" -c 'import json,sys;sys.exit(0 if json.load(open("frozen/eligible.json")) else 1)';then
 bash advance.sh "$1" "$2" closed
fi
