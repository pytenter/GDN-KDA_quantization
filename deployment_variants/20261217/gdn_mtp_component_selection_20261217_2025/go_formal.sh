#!/bin/bash
set -eu -o pipefail
umask 077
v=${1:-main1}
fit=${2:-fit2}
train=${3:-tr3}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "${GDN_SSH_HOST:?set an SSH alias}")
mkdir -p "$B/trained"
"${SSH[@]}" "cd $J;test \"\$(cat $fit/fit.rc)\" = 0;test \"\$(cat pilot/pilot.rc)\" = 0;cd pilot;python3 -B ../audit-cost.py pilot;cd ../$fit/trained;sha256sum summary.json selected.pt"
"${SSH[@]}" "cd $J/$fit;tar -czf - trained/summary.json trained/offset_audit_private.json fit.log fit.rc"|tar -C "$B" -mzxf -
"$P" release.py "$v"
bash release.sh "$v" "$fit" "$train"
