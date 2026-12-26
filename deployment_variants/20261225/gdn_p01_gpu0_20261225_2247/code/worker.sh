set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
cd "$D"
check_mask(){
  [[ "$CUDA_DEVICE_ORDER" == PCI_BUS_ID && "$CUDA_VISIBLE_DEVICES" == "$P01_UUID" && "$P01_UUID" == GPU-* ]]
  [[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$P01_UUID" ]]
  [[ "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" == "NVIDIA GeForce RTX 4090" ]]
}
check_mask
source "$(cat ops/origin)"/base.sh
check_mask
export MOTIVATION_GPU="$P01_UUID" EXT_GPU_UUID="$P01_UUID" DEVICE=0
export P12_RUN="$(basename "$D")" P12_DIGEST="$(sha256sum protocol.json|cut -d' ' -f1)"
export P12_PHASE=run Q4_LIMIT=4096 ABL_MODE=m1formal TASK="$2"
case "$TASK" in
  qual*)export Q4_LIMIT=128 P12_PHASE=qual ABL_MODE=p1check;;
esac
suite=online
export CROSS_AR=AR
if [[ $P12_PHASE == qual ]];then export CROSS_AR=qualAR;fi
if [[ "$TASK" == "$CROSS_AR" ]];then export ABL_MODE=ar;suite=ar;fi
case "$1" in
  9B) export M="$V/models/Qwen3.5-9B";;
  4B) test -d "$M";;
  *)exit 22;;
esac
source "$V/src/env_gpu.sh"
check_mask
[[ "$PY" == "$python" ]]
export W="$D/deploy/$1" ABL_PANEL="$D/deploy/$1"
export Q4_JOBS="$W/plans/$TASK.json" AUDIT_HASH="$(cat "$W/plans/$TASK.sha")"
export P01_PORT=49831 P01_ENC=49832
export PYTHONPATH="$W/src:$PYTHONPATH" SMOKE=0 EXT_PROFILE=0 PYTHONNOUSERSITE=1
export TRITON_CACHE_DIR="$W/cache/0/triton" FLASHINFER_WORKSPACE_BASE="$W/cache/0" TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE="$W/cache/0/modules" PYTHONPYCACHEPREFIX="$W/cache/bytecode"
export CUDA_CACHE_PATH="$D/nv_cache" TORCH_EXTENSIONS_DIR="$D/torch_ext" TORCHINDUCTOR_CACHE_DIR="$D/inductor"
export SGLANG_JIT_CACHE_DIR="$D/jit" NVCC_PREPEND_FLAGS="-ccbin=$HOME/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset EARLY_SYNC_DIAGNOSTIC PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
cd "$W"
sha256sum --quiet -c engine.sha256
test "$AUDIT_HASH" == "$(sha256sum "$Q4_JOBS"|cut -d' ' -f1)"
mkdir -p "$W/out/$TASK"
cd "$V"
check_mask
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]] || [[ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 256 ]] || ss -tlHn |awk '{print $4}' |grep -Eq ':(49831|49832)$';do sleep 45;done
check_mask
"$PY" -B - <<'PY'
import os,torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert p.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(p.uuid).removeprefix('GPU-')==os.environ['P01_UUID']
print('MASK_OK',p.name,torch.__version__,torch.version.cuda)
PY
check_mask
"$PY" -B -u "$W/src/online3.py" "$W/out/$TASK" --suite "$suite" --tuning "$W/frozen.json" --repeat 0
test -s "$W/out/$TASK/complete.json"

