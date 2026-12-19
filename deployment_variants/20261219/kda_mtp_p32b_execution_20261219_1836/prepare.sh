#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test -n "$1"
test "$(dirname "$1")" = "$(dirname "$PWD")"
mkdir ops frozen cache private raw
cp -p "$1"/private/{env,weights.rc,weights.sha,checks.log,inputs.json} private/
ln -s "$1"/private/reference private/reference
ln -s "$1"/raw private/scan
for f in anchors.json short.json assets.json inputs.csv models.json;do cmp "results/$f" "$1/results/$f";done
cmp results/short.json "$1/frozen/short.json"
cp results/short.json frozen/short.json
bash deploy.sh nat02 natural
