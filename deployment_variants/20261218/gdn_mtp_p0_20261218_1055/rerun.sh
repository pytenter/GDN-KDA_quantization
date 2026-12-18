#!/bin/bash
# Explicit reproduction from a fresh sibling directory. Never run in a previous collection.
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
base="$PWD/../gdn_mtp_component_selection_20261217_2025"
runtime="${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"
test -d "$base/main1"
test ! -e admission.claim
test ! -e short0
test ! -e gate.log
mkdir reproduction.claim
export PYTHONDONTWRITEBYTECODE=1
(cd "$base/main1"; sha256sum --quiet -c frozen.sha256)
(cd "$runtime/runtime/python/sglang";sha256sum --quiet -c "$OLDPWD/runtime.sha256")
(cd "$runtime/models/Qwen3.5-9B";sha256sum --quiet -c "$OLDPWD/weights.sha256")
for rep in rep2 rep3;do
 python3 -B tools/check_private_ar.py "$base" "$rep" > "$rep.json"
done
bash tools/unit.sh unitfix02 0 >unitfix02.log 2>&1
# Keep GPU assignments. Use the corrected AR collector from the start.
function stage_pair(){
 local i=$1 j=$2
 shift 2
 local u=$1 v=$2
 shift 2
 bash tools/start.sh "$i" 0 "$u" diag "$@"
 bash tools/start.sh "$j" 1 "$v" diag "$@"
 for run in "$i" "$j";do
  while ! test -s "$run/driver.rc";do sleep 15;done
  test "$(cat "$run/driver.rc")" = 0 || { echo "$run failed";exit 2; }
  if test -s "$run/out/x/complete.json";then
   python3 -B tools/summarize_diag.py "$run"
   if test -s "$run/out/a/complete.json";then
    CUDA_VISIBLE_DEVICES='' "${P0_TORCH_PYTHON:?set P0_TORCH_PYTHON}" -B tools/compare.py "$run"
   fi
  fi
 done
}
stage_pair orig01 red01 original decoder x
stage_pair ar00 ar01 original decoder a
stage_pair mm01 fix01 gemm aligned x a
stage_pair fix02 nogdn01 aligned2 nogdn x a
stage_pair nohead same1 nohead aligned2 x a
stage_pair noattn noproj noattn noproj x a
echo 0 > ablate0.rc
echo 0 > ablate1.rc
status=0
bash tools/gate.sh >gate.log 2>&1 || status=$?
echo "$status" >gate.rc
if [[ $status != 0 ]];then exit "$status";fi
python3 -B tools/collect.py received
