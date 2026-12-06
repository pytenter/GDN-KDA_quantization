# 在 RTX PRO 6000 上重现 GDN 4K 计时

使用一张 SM120 RTX PRO 6000 Blackwell Server Edition。原运行环境为 Python 3.12.3、vLLM 0.30.0、PyTorch 2.13.0+cu130、Triton 3.7.1、TileLang 0.1.12、FlashInfer 0.6.18.post1 和 Transformers 5.26.0。CUDA Toolkit 12.8.93 用于 JIT 编译，驱动为 595.58.03，卡的功耗上限为 600 W。下方命令使用已安装上述依赖的环境，并需要 `hf` CLI 和 `pyarrow`。

`vllm_4k.py` 使用 LeapQuant 作者的 vLLM 插件。SM120 上把普通步内核设为 `NSTAGE=2, NCG=1, NNW=2`，窗口合并内核设为 `NCG=1`，保留原 rank-4 INT8 W16 数学和 BF16 模型权重。`qual_vllm.py` 可以复查同精度下真 batch 2 与独立请求的贪心输出。

## 准备资产

从仓库根目录执行，`work` 是模型、token 和运行输出的工作目录。

```bash
repo=$(pwd -P)
bench="$repo/deployment_variants/20261206/gdn_pro6000_4k"
work=$(mktemp -d)
mkdir -p "$work/assets" "$work/results/4k" "$work/cache"

git clone https://github.com/leapquant/LeapQuant.git "$work/leapquant"
git -C "$work/leapquant" checkout cd137e74928ce7284aef087233a390360d3ff073
python -m pip install --no-deps "$work/leapquant"

hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir "$work/assets/Qwen3.5-9B"
hf download nvidia/SPEED-Bench throughput_32k/test-00000-of-00001.parquet \
  --repo-type dataset --revision fa4e669bee2a4393c56aa8ed05a7c667897f9590 \
  --local-dir "$work/speedbench"
cp "$repo/deployment_variants/20261205/kda_draft_budget_ablation/dataset.json" \
   "$work/assets/dataset.json"
python "$bench/freeze.py" "$work" \
  --archive "$work/speedbench/throughput_32k/test-00000-of-00001.parquet"
```

输入用 Qwen 的官方模板和 tokenizer 编码，关闭 thinking。每条保留提示起始部分、用户结束标记和完整的助手续写模板。上一步生成的 4,096-token 文件可对照公开输入哈希。Batch 32 和 128 取冻结顺序的前 32 和 128 条，256 使用全表。 [输入哈希](../../../results/gdn_pro6000_4k/inputs.json)

## 正式计时

将 `CUDA_VISIBLE_DEVICES` 设为一张目标卡。指向本机的 CUDA Toolkit 12.8 后，按原顺序跑三轮。每次调用独立加载模型。Batch 256 的 LeapQuant 第 2、3 轮使用独立的编译缓存目录，这与有效补跑一致。

```bash
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$work/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$work/cache/torchinductor"
export TILELANG_CACHE_DIR="$work/cache/tilelang"

for batch in 32 128 256; do
  for repeat in 1 2 3; do
    for precision in $(if [ "$repeat" = 2 ]; then printf 'lq fp'; else printf 'fp lq'; fi); do
      cache="$work/cache/vllm"
      if [ "$batch" = 256 ] && [ "$precision" = lq ] && [ "$repeat" != 1 ]; then
        cache="$work/cache/vllm-lq256-r$repeat"
      fi
      out="$work/results/4k/formal-$precision-b$batch-r$repeat"
      if VLLM_CACHE_ROOT="$cache" python -u "$bench/vllm_4k.py" "$work" "$out" \
        --precision "$precision" --batches "$batch" --repeat "$repeat" > "$out.log" 2>&1; then
        printf '0\n' > "$out.exit"
      else
        printf '%s\n' "$?" > "$out.exit"
      fi
    done
  done
done
```

资格检查可用同一入口的 `--qualification --steps 32 --batches 1` 或 `--batches 2`。第二条独立对照加 `--fixture-index 1`，文件夹名分别采用 `qual-fp-b1-r0-...`、`qual-fp-b2-r0-...`、`qual-second-fp-b1-r0-...`，LeapQuant 将 `fp` 换成 `lq`。然后运行 `python "$bench/qual_vllm.py" "$work/results/4k"`。

引擎配置、模型文件校验和及本地计时口径见运行清单。 [运行清单](../../../results/gdn_pro6000_4k/manifest.json) · [作者插件版本](https://github.com/leapquant/LeapQuant/tree/cd137e74928ce7284aef087233a390360d3ff073)
