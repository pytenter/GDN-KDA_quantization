#!/bin/bash
# Run on the experiment server from the P3.2d root. Only allowlisted numeric evidence.
set -euo pipefail
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
phase=$1
case "$phase" in replay|32K|8K) ;; *) exit 2;; esac
"$PY" -B private_recompute.py "$phase"
files=("$phase"_gate.json "$phase"_independent.json "$phase"_environment.json "$phase"_requests.csv)
if [[ "$phase" = replay ]];then
 files+=(replay_branches.jsonl.gz smoke.jsonl.gz)
else
 files+=("$phase"_rounds.jsonl.gz)
fi
cd results
sha256sum "${files[@]}" > "$phase".sha
tar czf "../ops/$phase.tgz" "${files[@]}" "$phase".sha
