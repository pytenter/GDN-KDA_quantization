#!/usr/bin/env bash
# One restartable per-device pipeline for the historical generation seeds.
set -euo pipefail
cd -- "$(dirname -- "$0")"
kind=$1
mkdir -p run/logs
exec 9>"run/$kind.gpu.lock"
flock 9
test -s "run/$kind/replay/complete.json"
if [[ ! -s run/$kind/codec_cuda.json ]]; then bash run.sh "$kind" check --device cuda; fi
if [[ ! -s run/$kind/fixed/complete.json ]]; then bash run.sh "$kind" offline; fi
bash run.sh "$kind" generate --mode smoke
# All arms use the same question and seed in the pilot. Its validated terminal
# record is also used in the full panel, so the pilot is never generated twice.
if [[ $kind == gdn ]]; then first=1; else first=11; fi
bash run.sh "$kind" generate --mode formal --questions "$first" --seeds 1
bash run.sh "$kind" generate --mode formal
