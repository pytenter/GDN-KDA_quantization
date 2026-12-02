#!/usr/bin/env bash
# Called by the completed whole-panel process via exec; its GPU context is released.
set -euo pipefail
cd -- "$(dirname -- "$0")"
kind=$1
bash run.sh "$kind" score
bash run.sh "$kind" paired_readouts
bash run.sh "$kind" summarize
python3 -u report_zh.py
python3 -u seal.py "$kind"
