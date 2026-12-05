#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
export GDN_LQ_FROZEN="$(dirname "$root")/dual_4090_splitverify_replay_20261204.n5KCF3"
study=$(cd "$root/../.." && pwd -P)
slot="${1:?physical GPU slot}"

case "$slot" in
  0) gpu=${GDN_KDA_GPU_LING_0:?set GDN_KDA_GPU_LING_0}; shared=gdn ;;
  1) gpu=${GDN_KDA_GPU_LING_1:?set GDN_KDA_GPU_LING_1}; shared=kda ;;
  *) exit 2 ;;
esac
owner="$root/owners/gpu$slot"
mkdir -p "$owner" "$root/attempts"
exec 7>"$root/gpu$slot.lock"
exec 8>"$GDN_LQ_FROZEN/$shared.lock"
flock -n 7
flock -n 8
if [[ "$slot" == 0 ]]; then
  exec 9>"$study/run/gdn.gpu.lock"
  flock -n 9
fi
if [[ -f "$owner/exit.code" && "$(cat "$owner/exit.code")" == 0 ]]; then exit 0; fi
previous=""
if [[ "${2:-}" == resume-d-gate ]]; then
  previous=$(cat "$owner/current")
  test "$(cat "$owner/exit.code")" = 1
  test "$(cat "$previous/stage")" = "$previous/gate-D"
  test "$(cat "$previous/gate-D/exit.code")" = 1
  for arm in A B; do
    test "$(cat "$previous/gate-$arm/exit.code")" = 0
    test -f "$previous/gate-$arm/qualified.json"
  done
  mv "$owner/current" "$previous/owner-current.txt"
  mv "$owner/exit.code" "$previous/owner-exit.code"
else
  test ! -e "$owner/current"
fi
attempt=$(mktemp -d "$root/attempts/gpu$slot.XXXXXXXX")
printf '%s\n' "$attempt" > "$owner/current"
printf '%s\n' "$$" > "$attempt/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$attempt/exit.code"; printf "%s\n" "$rc" > "$owner/exit.code"' EXIT
(cd "$root" && sha256sum -c --quiet SOURCE_SHA256SUMS)
(cd "$GDN_LQ_FROZEN" && sha256sum -c --quiet "$root/BACKEND_SHA256SUMS")
test "$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test "$(sha256sum "$study/run/gdn/endpoint_protocol.json" | cut -d' ' -f1)" =   5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152
export CUDA_VISIBLE_DEVICES="$gpu" DUAL_MODEL=gdn STAGE0_MODEL=gdn
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export PYTHONPATH=/srv/recurrent-assets/src/sglang-v0.5.19/python
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
cd "$study"

run_arm() {
  local block=$1 arm=$2 evidence="$attempt/$1-$2"
  local compute
  compute=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  if grep -Fxq "$gpu" <<< "$compute"; then
    echo "GPU already occupied at block $block arm $arm" >&2
    return 3
  fi
  mkdir "$evidence"
  export RIFT_ARM="$arm" STAGE0_SPEC_EVIDENCE="$evidence" STAGE0_SPEC_ON=1
  case "$arm" in
    A) export DUAL_ARM=leap STAGE0_SPEC_ON=0 ;;
    B) export DUAL_ARM=full ;;
    D) export DUAL_ARM=rift ;;
    *) return 2 ;;
  esac
  export DUAL_GATE=0 STAGE0_SPEC_AUDIT=0 RIFT_ACTION=timing
  if [[ "$block" == gate ]]; then
    export DUAL_GATE=1 STAGE0_SPEC_AUDIT=1 RIFT_ACTION=gate
  fi
  printf '%s\n' "$evidence" > "$attempt/stage.pending"
  mv "$attempt/stage.pending" "$attempt/stage"
  local rc=0
  "$py" -u -B "$root/source/formal.py" "$slot" "$block" > "$evidence/worker.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$evidence/exit.code"
  if [[ "$rc" != 0 ]]; then return "$rc"; fi
  test -f "$evidence/complete.json"
}
for arm in A B D; do
  if [[ -n "$previous" && "$arm" != D ]]; then
    ln -s "$previous/gate-$arm" "$attempt/gate-$arm"
    printf '%s\n' "$previous/gate-$arm" > "$attempt/reused-gate-$arm.source"
  else
    run_arm gate "$arm"
  fi
  test -f "$attempt/gate-$arm/qualified.json"
done
for block in 0 1 2; do
  order=$(python3 - "$root/plan.json" "$slot" "$block" <<'PY'
import json,sys
print(" ".join(json.load(open(sys.argv[1]))["slots"][sys.argv[2]]["blocks"][int(sys.argv[3])]["order"]))
PY
)
  for arm in $order; do run_arm "$block" "$arm"; done
done
python3 - "$root" "$slot" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
plan=json.loads((r/"plan.json").read_text())["slots"][sys.argv[2]]
n=0
for block in plan["blocks"]:
    for q,s in block["units"]:
        for arm in "ABD":
            assert (r/"endpoints/formal"/q/str(s)/arm/"score.json").is_file()
            n+=1
assert n==90
PY
printf '%s\n' "$(date -u +%FT%TZ)" > "$attempt/finished.utc"
