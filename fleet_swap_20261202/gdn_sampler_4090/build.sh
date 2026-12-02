#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
tk=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
inc=$("$py" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent / "include")')
rt=$("$py" -c 'import torch; from pathlib import Path; print(next(Path(torch.__file__).resolve().parents[1].glob("nvidia/cuda_runtime/lib/libcudart.so.12")))')
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$tk/bin/nvcc" -std=c++17 -O3 -arch=sm_89 --expt-relaxed-constexpr -ccbin /usr/bin/g++-11 -Xcompiler -fPIC -I"$inc" -I"$tk/include" -c noise.cu -o "$work/noise.o"
/usr/bin/g++-11 -shared "$work/noise.o" "$rt" -o "$work/qwen_noise.so"
install -m755 "$work/qwen_noise.so" qwen_noise.new.so
mv -f qwen_noise.new.so qwen_noise.so
