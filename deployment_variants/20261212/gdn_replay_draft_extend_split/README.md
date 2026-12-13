# GDN draft extension Split-KV

This compares two draft-extension CUDA Graphs in one SGLang engine. The ordinary path is native Triton extend. The new path uses the existing grouped history scan and causal suffix merge with 32 splits and FP32 partial outputs. Both paths keep the native four-position KV write, BF16 attention KV, original MTP, and full draft history. The target always uses 32-way grouped Split-KV, full history, and the existing FP32 ReplaySSM ring of length 16.

The inputs are prefixes of the archived continuous 32-way AIME26 question 30 trajectory. Both paths prefill the identical frozen token IDs. The 40K and 80K cases contain the original 178-token input followed by 40,704 and 81,664 archived generated tokens respectively. Each timed request continues naturally under greedy sampling for 256 output tokens with EOS ignored. Repeated measurements use the same input and model. The 80K input includes the archived trajectory's first EOS.

## Reproduce on the Shanghai RTX 4090

```bash
prior=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-kv-tune-20261212
forks=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-greedy-forks-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-split-new
src=deployment_variants/20261212/gdn_replay_draft_extend_split
mkdir -p "$root"/{source,results,logs,ops,cache}
for item in runtime models inputs; do ln -s "$prior/$item" "$root/$item"; done
ln -s "$prior/results/winner" "$root/archive"
cp "$prior"/source/{attention.py,long_decode.py,runner.py,trace_rounds.py,launch.sh} "$root/source/"
cp "$forks/source/detail.py" "$root/source/"
cp "$src"/{entry.py,draft_path.py,observe.py,reduce.py,run.sh} "$root/source/"
cd "$root"
sha256sum source/* > ops/source.sha256
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
bash source/run.sh smoke --smoke-only
bash source/run.sh formal --repeats 3
```

Qualification compares greedy decisions, target logits, usable draft logits, physical KV indices, and the 24 target layers' checkpoint and valid ring state. Forced rejection probes run only during qualification. The engine gates timing on qualification. Timings alternate order and use only fully submitted, uninstrumented rounds after warmup. Separate diagnostic rounds capture GPU event time for the entire draft extension and for its CUDA Graph. The reducer keeps every timed request and saves the first output divergence for each pair.

```bash
CUDA_VISIBLE_DEVICES= "${GDN_BENCH_PYTHON:-python3}" -B \
  source/reduce.py results/formal
```

The output directory stores qualification tensors and receipts, captured route and replay records, full requests, scheduler rounds, diagnostic events, per-request timing, and paired summaries.
