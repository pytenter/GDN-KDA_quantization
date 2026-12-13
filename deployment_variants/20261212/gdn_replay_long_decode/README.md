# GDN B-Replay long-decode bottleneck benchmark

The benchmark uses one GPU and TP1. The original Table A was measured on an RTX 4090 D. This run uses the ordinary RTX 4090 on the Shanghai rental, as approved. The manifest records the actual model and UUID. GPU 1 has a separate workload.

The model is Qwen3.5-9B at `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. It uses BF16 weights and attention KV, FP32 GDN state, the circular ReplaySSM path with ring length 16, full draft and target history, and the model's native MTP. NEXTN uses three proposals, top-1, and four target query positions. The SGLang 0.5.19 setup and CUDA Graph flags are inherited from Table A. `manifest.json`, `physical.json`, and `rounds.jsonl` identify the executed state path, actual positions and graph padding.

## Reproduce

Use an isolated run directory with the Table A SGLang environment, verified weight shard manifest, and Qwen checkpoint. Reuse the frozen `speed8.json` and `speed32.json`, including their warmup prompts. The source parquet revision is SPEED-Bench `fa4e669bee2a4393c56aa8ed05a7c667897f9590`. Table A's `prepare_inputs.py` can reconstruct the input manifests from its frozen data files. This runner verifies both input manifests byte for byte.

```bash
table_a_source=deployment_variants/20261211/gdn_replay_motivation
source=deployment_variants/20261212/gdn_replay_long_decode
run=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-long-decode-20261212
mkdir -p "$run"/{source,inputs,models,ops,results,logs}
cp "$table_a_source/"{runner.py,prepare_runtime.py,prepare_inputs.py,run.sh} "$run/source/"
cp "$source/"{long_decode.py,trace_rounds.py,drive.py,summarize.py} "$run/source/"
python3 -B "$run/source/prepare_runtime.py" "${SGLANG_PYTHON:?SGLang source directory}" "$run/runtime/python"
sed 's@/source/runner\.py@/source/long_decode.py@' "$run/source/run.sh" >"$run/source/run-long.sh"

# Bind only the allocated, idle GPU. Prepare the inputs and checkpoint links first.
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
python3 -B -u "$run/source/drive.py" "$run" --lock /tmp/gdn-replay-long-gpu0.lock
python3 -B "$run/source/summarize.py" "$run"
```

For a standalone request batch, use the same launch script with a fresh result path. Add `--profile` only to the profiling run.

```bash
bash "$run/source/run-long.sh" speed32 2 "$run/results/independent-32k-b2"
```

The first candidate is batch 2 on 32K. A candidate must show real full decode rounds, no batch split before any request finishes, no retraction or prefix reuse, four target query positions per request, and 8,192 committed output tokens per request with the length stop. Each higher candidate extends the frozen prompt prefix. The engine gets enough requested cache for the selected prompts, output budget, and temporary slots. The engine's own memory profiler may reduce that request. Its resolved limit and the actual failing stage are recorded separately. The chosen capacity runs supply the event-free measurements. The profiling repeats follow on both inputs, followed by the independent batch-1 control if the maximum common batch exceeds one.

Each batch uses a single call to SGLang. Generation is greedy and ignores EOS until the fixed output cap. Scheduler commit records give consecutive decode completion timestamps. The analysis uses only full active rounds entirely inside the first or last 1,024 output tokens for every request. It preserves each request's positions and drops terminal rounds with inactive rows. When asynchronous progress leaves the last segment without a common active round, the result is missing and the last jointly live positions remain visible in the summary.

The profile uses main-stream CUDA event intervals during the same uninterrupted generation, resolved once at the end. Draft time includes proposal and draft extend. `verify_forward` times the target model verification call. The dedicated accept and state-commit intervals cover their respective calls in verification. Any Replay checkpoint merge performed inside the target model remains in `verify_forward`. The remaining verify interval includes planning, GPU waits and post-processing. Results include GPU milliseconds per actual emitted token in addition to milliseconds per round. The profile's wall time is kept outside the primary throughput numbers.

The driver persists the subprocess return code before accepting a point. Completed attempts are reused with the recorded GPU, input, batch and profiling mode. If a run ends before its exit or result receipt, keep that attempt and inspect its log before giving the retry a fresh result directory. The generation stress test sets `ignore_eos=true` and carries no accuracy score.
