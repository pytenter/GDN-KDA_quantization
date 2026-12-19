#!/bin/bash
# Read-only reproduction. Use absolute paths regardless of invocation directory.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
I=$(basename "$S")
root=$(cd "$S/../../.." && pwd)
a=${PREVIOUS:-"$root/results/kda_mtp_p32a_short_chain_20261219_1743"}
d=${RESULTS:-"$root/results/$I"}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export PYTHON=$("${PYTHON:-python3}" -c 'import os,sys; print(os.path.abspath(sys.executable))')
(cd "$a" && shasum -a 256 -c "$S/parents.sha")
(cd "$S" && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$d" && shasum -a 256 -c SHA256SUMS >/dev/null)
cp -pR "$d/." "$tmp/"
bash "$S/all.sh" "$tmp" "$a"
(cd "$tmp" && shasum -a 256 -c SHA256SUMS >/dev/null)
echo "Regenerated tables, intervals, raw counter cross-checks and audit match."
