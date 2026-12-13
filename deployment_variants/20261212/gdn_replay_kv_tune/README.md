# GDN target-attention selection and continuous decode

This experiment uses Qwen3.5-9B, SGLang 0.5.19, TP1 and the Shanghai RTX 4090 (SM89). It uses the frozen 178-token AIME26 question 30, BF16 model weights and attention KV, a 16-position FP32 ReplaySSM ring, and native NEXTN with full draft and target history. One target verify handles all four causal query positions in a CUDA Graph. Greedy generation ignores EOS and stops at 81,920 output tokens.

## Prepare the independent directory

```bash
prior=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-split-kv-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-kv-tune-new
src=deployment_variants/20261212/gdn_replay_kv_tune
mkdir -p "$root"/{source,ops,logs,results,cache}
for part in runtime models inputs; do ln -s "$prior/$part" "$root/$part"; done
cp "$prior/ops/"{hardware.csv,weight-shards.json} "$root/ops/"
cp "$prior/source/"{attention.py,compare.py,qualification.py,runner.py,long_decode.py,trace_rounds.py,study.py,study_trace.py,analyze.py} "$root/source/"
cp "$src/"{capture.py,entry.py,capture_run.sh,bench.py,short.py,upstream.py,stages.py,reduce_long.py,choose.py,run.sh} "$root/source/"
sed 's@/source/compare\.py@/source/entry.py@' "$prior/source/run-pair.sh" > "$root/source/launch.sh"
sed 's@/source/entry\.py@/source/bench.py@' "$root/source/launch.sh" > "$root/source/launch-bench.sh"
sed 's@/source/entry\.py@/source/short.py@' "$root/source/launch.sh" > "$root/source/launch-short.sh"
cd "$root"
sha256sum source/* > ops/source.sha256
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
python="${GDN_BENCH_PYTHON:-python3}"
```

## Select a route

```bash
bash source/capture_run.sh
bash source/run.sh bench
"$python" -B source/choose.py "$PWD"
```

The one capture trajectory stores live layer 3 Q/K/V near all three milestones. It saves the original physical indices, query and suffix positions, KV page size, and the actual mask mode. The replay restores data at the original physical slots. It compares the two kernels underlying each split path together in a CUDA Graph. The FlashInfer qualification requests the stock FA2 CUDA paged-append kernel with default scheduling and with a page chunk intended to produce 16 splits. It requires FP32 partial vectors and merge, then casts the completed output to the model's BF16 dtype. One-time planning is outside the attention-only measure. On the tested FlashInfer 0.6.7.post3 installation, the requested FP32 specialization fails in `cp_async.cuh`. The sweep records the compilation error for both FlashInfer routes.

All paths are checked against CPU FP64 causal attention on the same four query rows. Changing the final speculative position tests that its KV is invisible to the preceding three queries. Each milestone has 21 shuffled paired repetitions. Unrelated device traffic precedes each timing interval to limit cross-run cache reuse. The score gives equal weight to normalized median latency at 40K and 80K. A margin of 3% or less between the two best scores triggers the short full-model comparison.

```bash
first=$(python3 -c 'import json; print(json.load(open("decision.json"))["kernel_primary"])')
second=$(python3 -c 'import json; print(json.load(open("decision.json"))["kernel_runner_up"])')
# Run these for a close comparison. Each uses separate 40K and 80K prefixes.
bash source/run.sh short "$first"
bash source/run.sh short "$second"
"$python" -B -c "import sys; from pathlib import Path; sys.path.insert(0, 'source'); from short import compare; compare(Path('.'),sys.argv[1:])" "$first" "$second"
"$python" -B source/choose.py "$PWD" --after-short
```

The optional short comparison prefills the frozen real token prefixes and forces the same subsequent candidates. It pairs only rounds with equal committed inputs, candidates and query positions. It leaves a receipt for any route which cannot start or hold the verified Graph configuration. This test is independent of the continuous timing.

## Run the chosen configuration

```bash
winner=$(python3 -c 'import json; print(json.load(open("decision.json"))["winner"])')
bash source/run.sh winner "$winner"
for x in results/winner-nodes.*.nsys-rep; do
    nsys export -t sqlite -o "${x%.nsys-rep}.sqlite" "$x"
done
"$python" -B source/reduce_long.py "$PWD" "$winner"
```

The winner starts from the same original 178 tokens and generates 81,920 continuously. Nsight capture is active in one brief region near the center of each trailing 2,048-token interval. CUDA events and per-Graph kernel traces are recorded only in those regions. The official scheduler timing excludes all profiled rounds, six guard rounds around the instrumented section and capture boundary, and any final round clipped by the output cap. Both measurements preserve the same live trajectory. The report records their independent token counts and context ranges. Each GPU-stage cost per token uses its own total event or kernel duration divided by the actual committed token count in the profiling range. The reducer joins the tagged target Graph and its neighboring draft Graphs, checks that the target scan grid uses the selected split count, and reports interval overlaps.
