#!/bin/bash
# Strictly ordered one-shot P0 admission. No recursive relaunch on a failed job.
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
test ! -e admission.claim
mkdir admission.claim
export PYTHONDONTWRITEBYTECODE=1
wait_flag(){
 while ! test -s "$1";do sleep 15;done
 test "$(cat "$1")" = 0 || { echo "FAIL $1";exit 80; }
}
compare_diag(){
 local a=$1;shift
 python3 -B tools/summarize_diag.py "$a"
 CUDA_VISIBLE_DEVICES='' "${P0_TORCH_PYTHON:?set P0_TORCH_PYTHON}" -B tools/compare.py "$a" "$@"
}
wait_flag ablate0.rc
wait_flag ablate1.rc
for a in ar00 ar01 fix02 same1 nohead noattn noproj nogdn01;do wait_flag "$a/driver.rc";done
compare_diag orig01 ar00
compare_diag red01 ar01
for a in fix02 same1;do
 compare_diag "$a"
 python3 -B tools/probe_gate.py "$a"
done
for a in nohead noattn nogdn01 noproj;do compare_diag "$a";done
for stage in short long panel;do
 echo "ADMIT $stage $(date -u)"
 for d in 0 1;do
  bash tools/frozen.sh "$stage$d" "$d" aligned2 "$stage"
 done
 if [[ $stage = panel ]];then
  python3 -B tools/dry.py panel0 panel1
  for d in 0 1;do
   for f in online3.py strict.py numeric.py coherent.py align_attention.py attention.py;do
    cmp "long$d/src/$f" "panel$d/src/$f"
   done
   cmp "short$d/config.json" "panel$d/config.json"
  done
  (cd "${GDN_RUNTIME_ROOT:?set GDN_RUNTIME_ROOT}"/runtime/python/sglang;sha256sum --quiet -c "$OLDPWD/runtime.sha256")
 fi
 for d in 0 1;do
  if [[ $stage == panel ]];then
   bash tools/entry.sh "$stage$d" "$d" $(python3 -B tools/order.py "$d")
  elif [[ $d == 0 ]];then bash tools/entry.sh "$stage$d" "$d" a x
  else bash tools/entry.sh "$stage$d" "$d" x a;fi
 done
 for d in 0 1;do wait_flag "$stage$d/driver.rc";done
 python3 -B tools/panel_check.py "${stage}0" "${stage}1"
 python3 -B tools/independent.py "${stage}0" "${stage}1"
 python3 - "$stage" <<'PY'
import json,sys,pathlib
r=sys.argv[1]
t=sum([json.load(open(f'{r}{d}/rows.json'))for d in [0,1]],[])
assert len(t)==dict(short=40,long=16,panel=512)[r]
bad=[(a['key'],a['method'],a['vs_ar']) for a in t if not a['vs_ar']['exact']]
print('MATCH',r,len(t)-len(bad),len(t),'DIFFERENCES',bad[:5])
pathlib.Path(r+'_disagreement.json').write_text(json.dumps(bad))
if r!='panel' and bad:raise SystemExit(81)
PY
 echo "VERIFIED $stage $(date -u)"
 sleep 5
done
