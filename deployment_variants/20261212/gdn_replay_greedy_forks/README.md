# GDN B-Replay greedy fork diagnosis

Use the same Shanghai RTX 4090 and the frozen Split-KV experiment from this repository. The diagnostics retain the full prefix and begin from the original input, so both the target KV pool and the FP32 ReplaySSM ring accumulate through real decoding. Both target attention launches and the FP32 Split-KV intermediates use the previously qualified implementation.

## Reproduce

```bash
prior=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-split-kv-20261212
study=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-verify-study-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-greedy-forks-new
src=deployment_variants/20261212/gdn_replay_greedy_forks
mkdir -p "$root"/{source,ops,logs,results,cache,archive}
for item in runtime models inputs; do ln -s "$prior/$item" "$root/$item"; done
cp "$prior"/ops/weight-shards.json "$root/ops/"
cp "$prior"/source/{attention.py,compare.py,qualification.py,runner.py,long_decode.py,trace_rounds.py,study.py,study_trace.py} "$root/source/"
cp "$src"/{entry.py,fork_trace.py,detail.py,reduce.py,run.sh} "$root/source/"
sed 's@/source/compare\.py@/source/entry.py@' "$prior/source/run-pair.sh" > "$root/source/launch.sh"
ln -s "$prior/results/extend-throughput" "$root/archive/b2-extend"
ln -s "$prior/results/grouped-throughput" "$root/archive/b2-grouped"
ln -s "$study/results/positions" "$root/archive/b1-extend"
ln -s "$prior/results/positions" "$root/archive/b1-grouped"
cd "$root"
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
bash source/run.sh b2-extend speed32 extend
bash source/run.sh b2-grouped speed32 grouped
bash source/run.sh b1-extend aime30 extend
bash source/run.sh b1-grouped aime30 grouped
python="${GDN_BENCH_PYTHON:-python3}"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 "$python" -B source/reduce.py "$PWD"
```

The reducer writes the fixed-candidate commands' arguments into `ops/cross-plan.json`. It prepares one common plan when the natural candidates agree and cross plans when they differ. Run each entry as `bash source/run.sh <name> <input> <route> <plan>`, then run the reducer with `--final`. A forced plan must match the live request IDs, candidate positions and full-prefix hashes. The candidate root is the last committed token and stays fixed.

For the two 32K prompts the generation cap is 144. For the 178-token AIME prefix it is 512. The original context limit, KV capacity, input IDs, sampler, request order, graphs and warmup remain in use. AIME still streams with interval 64. No measured throughput is produced. A short run can target an observed shifted fork with `GDN_FORK_ANCHORS` set to the original batch order's `output_before` array. Start that run from the same original prompt.

## Read the evidence

- `verify.jsonl` records actual NEXTN input IDs, target logit rows, greedy accept indices, submitted token IDs and whether the final token is a correction or a bonus. A query at zero-based absolute position `p` predicts `p + 1`. Candidate zero is already committed before that round.
- `first.pt`, `fork.pt` and `following.pt` retain full logits, decoder layer snapshots, prefix index checks, KV content hashes and ReplaySSM state digests from the real captured forward. First and fork points replay both exact attention kernels on the first full-attention layer's live Q/K/V and physical KV mapping. The selected heads use an independent CPU FP64 dense reference and an FP64 remerge of actual FP32 split partials.
- `summary.json` contains the verified first differences, original/fixed candidates, contested logits, full-state and layer comparisons. `ops/` retains true process exits and source hashes. Full tensor receipts stay on the server.
