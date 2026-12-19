#!/usr/bin/env bash
# Recompute on a private temporary copy. Never mutate the published measurements.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
py=$("${PYTHON:-python3}" -c 'import sys;print(sys.executable)')
prev="${P31:-$here/../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424}"
old="${P27:-$here/../../../results/kda_mtp_p26_p27_20261219_1012}"
d="${RESULTS:-$here/../../../results/kda_mtp_p32a_short_chain_20261219_1743}"
out=$(mktemp -d "${TMPDIR:-/tmp}/kda-short-XXXXXXXX")
echo "Recompute $out"
cd "$here"
# A partially synced checkout may contain P2.6 but lack the two P2.7 records.
if [[ ! -f "$old/natural_rounds.jsonl.gz" || ! -f "$old/strict_branches.csv" ]]; then
 old="$out/p27";mkdir "$old"
 for f in natural_rounds.jsonl.gz strict_branches.csv;do
  git show "4883acdb35f1fa6cf7ba6083a1861d585773993d:results/kda_mtp_p26_p27_20261219_1012/$f" > "$old/$f"
 done
fi
"$py" - "$old" "$prev" <<'PARENTS'
import hashlib,sys
from pathlib import Path
for line in Path('parents.sha').read_text().splitlines():
 digest,j,f=line.split()
 assert hashlib.sha256((Path(sys.argv[int(j)])/f).read_bytes()).hexdigest()==digest,f
PARENTS
"$py" test_cpu.py
"$py" source_audit.py "$d"
"$py" - "$d" "$out" <<'PY'
from shared import *
from shutil import copyfile
import sys
d,o=map(Path,sys.argv[1:])
for root in (Path('.'),d):
 for line in (root/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);assert sha(root/n)==h,n
for n in ('inputs.csv','models.json','protocol.json','trajectory.jsonl.gz','anchors.json','history.json','combination_gate.json','verification.json'):
 copyfile(d/n,o/n)
for phase in ('scan','branch','both'):
 for p in (list(d.glob(phase+'_branches.jsonl.gz'))+list(d.glob(phase+'_requests.csv'))):copyfile(p,o/p.name)
PY
"$py" history.py "$prev" "$old" "$out"
"$py" learn.py "$out"
"$py" retry_audit.py "$out" "$d/retry/pair01" "$d/retry/pair02"
"$py" features.py "$out"
"$py" cost.py "$out"
"$py" whole.py "$out"
"$py" resolution.py "$out"
"$py" matched.py "$out"
"$py" effects.py "$out"
"$py" verify_public.py "$out" "$prev"
"$py" publish.py "$out"
"$py" conclude.py "$out"
"$py" verify_tables.py "$d" "$out"
