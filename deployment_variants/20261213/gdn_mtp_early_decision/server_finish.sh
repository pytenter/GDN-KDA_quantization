#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$root/source:${GDN_ANALYSIS_PATH:-$PWD/analysis-libs}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python="${GDN_BENCH_PYTHON:-python3}"
collector="$root/source/analysis"
sha256sum --quiet -c ops/server-analysis-source.sha256
sha256sum --quiet -c ops/decision-freeze.sha256
while [[ ! -s ops/formal.exit || ! -s ops/depth-repair.exit ]]; do
    sleep 20
done

date -u +%FT%TZ > ops/server-analysis.start
status=0
for program in summarize_online.py summarize_depth.py summarize_trace.py report_early.py plot_early.py; do
    rc=0
    "$python" -B -u "$collector/$program" "$root" || rc=$?
    if (( rc != 0 )); then
        status=1
    fi
done
verify_status=0
"$python" -B - "$status" <<'PY' || verify_status=$?
import hashlib,json,sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

out=Path("analysis")
records=Path("ops")
observations=read("results/test/complete.json")
online=read(out/"online-results.json")
figures=read(out/"figures/manifest.json")
phases=["timeline","depth-16","depth-32","test","wide-qualify","wide-dloop"]
phases.extend(f"{side}-{panel}-r{repeat}" for panel in ("primary","confirmation")
              for repeat in range(3) for side in ("ar","online"))
errors={}
for phase in phases:
    exit_path=records/f"{phase}.exit"
    receipt=Path(f"results/{phase}/complete.json")
    if not exit_path.exists() or exit_path.read_text().strip()!="0" or not receipt.exists():
        errors[phase]=(exit_path.read_text().strip() if exit_path.exists() else "missing")
    elif not read(receipt)["passed"]:
        errors[phase]="receipt did not pass"
verified={}
for path in sorted(out.rglob("*")):
    if path.is_file():
        verified[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
decision=hashlib.sha256(Path("decision.json").read_bytes()).hexdigest()
success=not errors and int(sys.argv[1])==0 and observations["prompts"]==128 and online["passed"] and figures["complete"]
value=dict(passed=bool(success),independent=observations["prompts"],online_complete=online["completed"],
           online_planned=online["planned"],wide=bool(online.get("wide_probe")),decision=decision,
           problems=errors,files=verified)
tmp=records/"server-final-verification.tmp"
tmp.write_text(json.dumps(value,ensure_ascii=False)+"\n")
tmp.replace(records/"server-final-verification.json")
raise SystemExit(0 if success else 1)
PY
if (( verify_status != 0 )); then
    status=1
fi
date -u +%FT%TZ > ops/server-analysis.end
printf "%s\n" "$status" > ops/server-analysis.exit
exit "$status"
