# Shared settings for the PRO 6000 run and its independent replay checks.
: "${PRO_GPU_UUID:?Set PRO_GPU_UUID from nvidia-smi for the selected GPU}"
export CUDA_VISIBLE_DEVICES="$PRO_GPU_UUID"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST=12.0a
export PYTHONPATH="$root/source${PRO_SGLANG_SOURCE:+:$PRO_SGLANG_SOURCE/python}${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$root/cache/triton}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$root/cache/tilelang}"
export PRO_GPU_LOCK="${PRO_GPU_LOCK:-${TMPDIR:-/tmp}/kda-pro6000-$PRO_GPU_UUID.lock}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TRITON_CACHE_DIR" "$TILELANG_CACHE_DIR"
