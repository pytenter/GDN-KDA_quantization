# Qwen3.5-9B GDN ReplaySSM

The measured engine uses the circular GDN speculative verify path in the
SGLang 0.5.19 study build. The overlay selects the periodic GDN mode and
accounts for its ring buffers. Both speculative engines share the same
target embedding and LM head with the native Qwen MTP before memory profiling.
Replay advances the ring cursor by the accepted prefix and folds the FP32
checkpoint as needed for the next four-position verifier window.

Use the environment and pinned checkpoint recorded in the
[protocol](../../../results/gdn_replay_motivation/protocol.json). Point
`GDN_BENCH_PYTHON` at its Python executable, `CUDA_HOME` at CUDA 12.8,
and `SGLANG_STUDY_SOURCE` at the original SGLang Python tree. The overlay
records base and modified SHA-256 values. The experiment measured one RTX
4090 D with compute capability 8.9.

```bash
variant=deployment_variants/20261211/gdn_replay_motivation
run_root=$(mktemp -d)
mkdir -p "$run_root"/{source,models,inputs,ops,logs,results}
cp "$variant/"{*.py,run.sh} "$run_root/source/"
ln -s "$GDN_FIXTURE_RUN/models/Qwen3.5-9B" "$run_root/models/Qwen3.5-9B"
ln -s "$GDN_FIXTURE_RUN/inputs/gsm8k-test.parquet" "$run_root/inputs/gsm8k-test.parquet"
ln -s "$GDN_FIXTURE_RUN/inputs/throughput_8k.parquet" "$run_root/inputs/throughput_8k.parquet"
ln -s "$GDN_FIXTURE_RUN/historical-32k" "$run_root/historical-32k"
cp "$GDN_FIXTURE_RUN/ops/weight-shards.json" "$run_root/ops/"
"$GDN_BENCH_PYTHON" -B "$run_root/source/prepare_runtime.py" \
  "$SGLANG_STUDY_SOURCE" "$run_root/runtime/python"
"$GDN_BENCH_PYTHON" -B "$run_root/source/prepare_inputs.py" "$run_root"
export MOTIVATION_GPU GDN_BENCH_PYTHON CUDA_HOME
bash "$run_root/source/run.sh" A smoke "$run_root/results/smoke-A" --limit 2 --cap 80
bash "$run_root/source/run.sh" B-Snapshot trace "$run_root/results/fixed-snapshot" \
  --limit 1 --cap 48 --eager --reference "$run_root/results/smoke-A/batches.jsonl"
bash "$run_root/source/run.sh" B-Replay trace "$run_root/results/fixed-replay" \
  --limit 1 --cap 48 --eager --reference "$run_root/results/fixed-snapshot"
"$GDN_BENCH_PYTHON" -B "$run_root/source/verify_trace.py" \
  "$run_root/results/fixed-snapshot" "$run_root/results/fixed-replay" \
  "$run_root/results/qualification.json"
"$GDN_BENCH_PYTHON" -B -u "$run_root/source/drive.py" "$run_root"
"$GDN_BENCH_PYTHON" -B "$run_root/source/summarize.py" "$run_root/results" "$run_root/report"
```

`GDN_FIXTURE_RUN` contains the four pinned Qwen weight shards, the benchmark
Parquets, the historical 32K prompt manifest and matching tokenizer receipt,
and the weight manifest. The dataset revisions and final prompt hashes are
available in the public protocol. The B and C SPEED-Bench arms retain full
target history. C reads a 2,048-position draft window containing four sink
positions and up to 2,044 recent positions. Temporary proposals are counted
separately.

[Three experiment tables](../../../results/gdn_replay_motivation/README.md) ·
[ReplaySSM](https://arxiv.org/pdf/2610.13778)
