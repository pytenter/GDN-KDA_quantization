#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
mkdir -p report
exec 7>report/finalize.lock
flock -n 7
export CUDA_VISIBLE_DEVICES=""
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
while true; do
  ready=1
  for model in gdn kda; do
    control="controls/$model"
    if [[ ! -s "$control/owner.current" ]]; then
      ready=0
      break
    fi
    owner=$(cat "$control/owner.current")
    if [[ ! -s "$owner/exit.code" ]]; then
      ready=0
      break
    fi
  done
  [[ $ready == 0 ]] || break
  sleep 30
done
"$py" -B -u source/summarize.py
