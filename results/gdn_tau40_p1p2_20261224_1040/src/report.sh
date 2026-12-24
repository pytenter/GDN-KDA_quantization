#!/bin/bash
set -euo pipefail
umask 077
cd "$1"
test -f site/report.ready
sha256sum --quiet -c site/report.ready
PYTHONPATH="$KIT" "$PY" -B site/report.py "$RUNROOT"
