#!/usr/bin/env bash
# Regenerate CPU-only results in a fresh location without mutating checked-in files.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
results="$base/../../../results/kda_mtp_p2_20261218_2126"
py="${PYTHON:-python3}"
export PYTHON="$py" PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
dest="$(mktemp -d "${TMPDIR:-/tmp}/ling-p2.XXXXXXXX")"
echo "Reproduction directory: $dest"
export MPLCONFIGDIR="$dest/mpl"
"$py" -B - "$base" "$results" <<'PY'
import sys,hashlib,json
from pathlib import Path
for d in map(Path,sys.argv[1:]):
    for line in (d/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest, name
root=Path(sys.argv[2])
p=json.loads((root/'protocol.json').read_bytes())
for filename,key in [('panel.csv','panel_sha'),('online.csv','queue_sha')]:
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==p[key]
PY
mkdir "$dest/frozen" "$dest/results"
cp "$results/online.csv" "$dest/frozen/"
"$py" -B "$base/src/cpu.py" "$dest"
"$py" -B "$base/src/oracle.py"
cp "$results/"*.csv "$results/"*.json "$dest/results/"
bash "$base/src/recalc.sh" "$dest/results"
"$py" -B "$base/src/verify_panel.py" "$dest/results"
"$py" -B "$base/src/check_bundle.py" "$dest/results"
"$py" -B - "$results" "$dest/results" <<'PY'
import sys,csv,math,json
from pathlib import Path
a,b=map(Path,sys.argv[1:])
def compare(u,v):
    if u==v: return True
    if isinstance(u,list) and isinstance(v,list):return len(u)==len(v) and all(compare(i,j) for i,j in zip(u,v))
    if isinstance(u,str) and isinstance(v,str) and u.startswith('[') and v.startswith('['):return compare(json.loads(u),json.loads(v))
    try:return math.isclose(float(u),float(v),rel_tol=1e-9,abs_tol=1e-9)
    except (TypeError,ValueError):return False
n=0
for name in json.loads((b/'regeneration.json').read_text())['derived']:
    if not name.endswith('.csv'):continue
    with (a/name).open() as f,(b/name).open() as g:
        for i,(x,y) in enumerate(zip(csv.DictReader(f),csv.DictReader(g),strict=True)):
            assert set(x)==set(y)
            for k in x:
                # The index of a zero training residual is platform-dependent.
                if name=='T4_fits.csv' and k in ('max_k','max_rel_k') and max(abs(float(z['max_abs'])) for z in (x,y))<1.e-9: continue
                assert compare(x[k],y[k]),(name,i,k,x[k],y[k])
            n+=1
print('Matched published derived CSV rows:',n)
PY
echo "Reproduced: $dest/results/SUMMARY.md"
