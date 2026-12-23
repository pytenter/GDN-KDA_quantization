#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-python3}
"$py" -B scripts/merge.py
"$py" -B scripts/windows.py 4B 9B
"$py" -B scripts/analyse.py 4B 9B
"$py" -B scripts/independent.py 4B 9B
"$py" -B scripts/full128.py
"$py" -B scripts/secondary.py
"$py" -B scripts/final_audit.py
"$py" -B scripts/report.py
