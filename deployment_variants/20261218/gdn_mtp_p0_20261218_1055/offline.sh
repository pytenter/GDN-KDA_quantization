#!/bin/bash
# CPU tail only. No permission to relaunch workloads or edit prior releases.
set -eu -o pipefail
umask 077
cd "$(dirname "$0")"/..
mkdir offline.claim
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
while ! test -s gate.rc;do
 if ! tmux has-session -t '=p0-gate' 2>/dev/null && ! test -s gate.rc;then echo "gate unavailable";exit 80;fi
 date -u
 for n in panel0 panel1;do
  echo "$n" "$(find "$n/out" -path '*/requests/*.json' | wc -l)" "$(tail -1 "$n/driver.log")"
  if test -s "$n/driver.rc" && ! grep -qx '0' "$n/driver.rc";then echo "$n failed";exit 81;fi
 done
 sleep 45
done
test "$(cat gate.rc)" = '0'
test ! -e final
mkdir final.part
for n in panel0 panel1;do
 ( cd "$n";sha256sum --quiet -c frozen.sha256 )
done
(cd "${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"/runtime/python/sglang;sha256sum --quiet -c "$OLDPWD/runtime.sha256")
(cd "${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"/models/Qwen3.5-9B;sha256sum --quiet -c "$OLDPWD/weights.sha256")
python3 -B tools/collect.py final.part/receipts
cp tools/reference.json final.part/
python3 -B tools/summarize.py final.part/receipts final.part
python3 -B tools/counts.py final.part/receipts final.part
python3 -B tools/report.py final.part
(cd final.part;find . -type f -not -path ./SHA256SUMS -print0|LC_ALL=C sort -z |xargs -0 sha256sum >SHA256SUMS;sha256sum --quiet -c SHA256SUMS)
mv final.part final
date -u
echo "P0 CPU analysis verified"
