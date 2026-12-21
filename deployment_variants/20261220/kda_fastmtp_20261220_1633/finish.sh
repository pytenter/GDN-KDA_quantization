#!/usr/bin/env bash
set -euo pipefail
source base.sh
if [[ "${1:-all}" == all ]];then
  bash training.sh smoke smoke1
  bash training.sh formal
fi
"$PY" deploy.py S1 R4
for q in A S1 R4;do
 if test -s raw/$q/complete.json;then continue;fi
 attempt="$q-${2:-v1}"
 bash stage.sh "$q" "$attempt" B quality
 test -s raw/$q/complete.json
done
"$PY" score.py
"$PY" Ling_KDA_FastMTP/panel.py fixed --scores results/native_scores.csv > private/score2.json
"$PY" recompute.py results
