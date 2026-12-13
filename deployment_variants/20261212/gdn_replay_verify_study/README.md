# GDN B-Replay target verification and continuous decode

Use the idle RTX 4090 from the prior long-decode run. Execute both experiments at TP1. The original SGLang overlay, checkpoint, FP32 GDN state, BF16 weights and attention KV, full draft and target history, native MTP, 16-position Replay ring, greedy sampling and CUDA Graph remain in use. The study observes the existing execution path.

## Prepare an isolated run

```bash
previous=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-long-decode-20261212
run=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-verify-study-20261212
src=deployment_variants/20261212/gdn_replay_verify_study
mkdir -p "$run"/{source,ops,inputs,results,logs,qualification}
ln -s "$previous/runtime" "$run/runtime"
ln -s "$previous/models" "$run/models"
cp "$previous/ops/weight-shards.json" "$run/ops/"
cp "$previous/source/"{runner.py,long_decode.py,trace_rounds.py} "$run/source/"
cp "$src/"{study.py,study_trace.py,freeze_aime.py,analyze.py} "$run/source/"
for f in speed32.json speed8.json gsm8k.json; do
    ln -s "$previous/inputs/$f" "$run/inputs/$f"
done
sed 's@/source/long_decode\.py@/source/study.py@' "$previous/source/run-long.sh" >"$run/source/run-study.sh"

# Use the original, SHA-pinned protocol file from the historical GDN run.
protocol="${GDN_ENDPOINT_PROTOCOL:?Frozen GDN protocol}"
python3 -B "$run/source/freeze_aime.py" "$protocol" "$run/models/Qwen3.5-9B" "$run/inputs/aime30.json"
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
cd "$run"
```

## Target verification at batch 2

The event-free baseline is the independently completed `32k-b2-throughput` run in the original experiment. The new run uses the identical two prompt arrays and generates all 8,192 tokens again. It measures GPU kernel nodes inside the CUDA Graph in two regions. Accept/commit are timed using the previous harness. The reducer verifies full output hashes and verify counts against the baseline, joins only CUDA graph launches inside the target-forward NVTX spans, and matches the nodes to full scheduler rounds.

```bash
GDN_STUDY_MODE=verify flock -n /tmp/gdn-replay-long-gpu0.lock \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=repeat:2 -o results/verify-nodes \
  bash source/run-study.sh speed32 2 results/verify --profile
for report in results/verify-nodes.*.nsys-rep; do
    nsys export -t sqlite -o "${report%.nsys-rep}.sqlite" "$report"
done
python3 -B source/analyze.py . --baseline "$previous/results/32k-b2-throughput"
```

The exact fold is a separate kernel inside the Graph. It runs its checkpoint update only on rows whose `is_flush` flag is set and whose ring write position is positive. Two circular kernels perform verify readout for flush and non-flush rows, respectively. Each row's flags and history pointers are read after the target forward and before the accept/commit code advances the cursors. Counts are grouped by 0, 1 or 2 flushing requests at the same Graph shape.

## Continuous decode at batch 1

`results/long_decode/README.md`, `results/long_decode/windows.jsonl`, and `deployment_variants/20261205/dual_4090_long_decode/benchmark.py` document the old definition. The milestones are output positions 10,240, 40,960 and 81,920. The intended trailing window is 2,048 tokens. The actual numerator and denominator use the two emitted stream packets. This run reuses the original 178-token question 30, seed 1, forced output length and 64-token stream interval. It uses the current greedy B-Replay sampler. The historical AIME run used stochastic sampling and presence penalty. The output trajectory is therefore specific to the new configuration.

```bash
GDN_STUDY_MODE=positions flock -n /tmp/gdn-replay-long-gpu0.lock \
  bash source/run-study.sh aime30 1 results/positions
python3 -B source/analyze.py . --positions
```

One uninterrupted decode reaches the last milestone. Actual stream packets determine throughput, wall time per round and committed tokens per round. GPU stage averages use complete rounds in the nominal trailing 2,048-output-token interval, which keeps the same stage window rule when stream packets overshoot the milestone. CUDA events record draft proposal, draft extend and target verify. The runner reads them after generation. The lightweight event instrumentation is part of the measured wall clock. `stream.json` keeps actual packet endpoints and EOS position, `rounds.jsonl` keeps scheduler commits, and `study-rounds.jsonl` keeps actual KV positions and per-stage GPU intervals. The physical receipt and `capacity.json` record the context and KV headroom before generation.

The reducer also reports throughput and commit counts from the exact scheduler intervals. When a stream lacks a packet near a milestone's window start, the packet span is flagged as expanded. Use the scheduler interval measurements for all three points in that case, keeping the packet data for comparison with the historical definition.
