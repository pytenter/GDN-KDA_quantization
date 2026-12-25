#!/bin/bash
# Release adaptation of the private weight check. Only digest matches are published.
set -euo pipefail
umask 077
here=$PWD
: "${PREVIOUS:?Set PREVIOUS to the private P2 run}"
source "$(cat ops/origin)"/base.sh
for n in 9B 4B; do
    a="$M"
    if [[ $n == 9B ]]; then a="$V/models/Qwen3.5-9B"; fi
    (cd "$a" && sha256sum -c --quiet "$PREVIOUS/repo/results/gdn_ablation384_20261223_1607/data/$n.sha256")
    echo "$n PASS"
done
touch "$here/checks/weights.ok"
