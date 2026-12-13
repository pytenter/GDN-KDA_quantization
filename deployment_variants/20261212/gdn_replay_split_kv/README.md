# GDN B-Replay grouped split-KV verification on RTX 4090

The frozen SGLang 0.5.19 run on SM89 uses `extend_attention_fwd` for target verification. Its built-in grouped verifier is gated on gfx95 and the stock Qwen dispatch further restricts local KV heads. The existing verifier kernels support four local KV heads with four query heads per group. Their source hash matches the SGLang source previously ported to the PRO 6000 vLLM experiment.

The isolated launcher enables those two kernels for target verification and fixes the long-prefix split count at 16. Each KV tile serves its group of query heads and all four candidate positions. The second kernel merges the splits and applies causal attention on the verification suffix. The launcher keeps FP32 partials for the merge. Native SGLang still allocates and writes the KV cache. The grouped kernel consumes the full native prefix index table. Both branches use BF16 K/V and weights, full draft history, FP32 GDN state, the 16-position ReplaySSM ring, TP1, and CUDA Graph. Only the target attention dispatch changes.

## Prepare inputs and runtime

```bash
previous=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-long-decode-20261212
study=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-verify-study-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-split-kv-new
src=deployment_variants/20261212/gdn_replay_split_kv
mkdir -p "$root"/{source,ops,logs,inputs,results}
ln -s "$previous/runtime" "$root/runtime"
ln -s "$previous/models" "$root/models"
cp "$previous/ops/weight-shards.json" "$root/ops/"
cp "$previous/source/"{runner.py,long_decode.py,trace_rounds.py} "$root/source/"
cp "$previous/source/summarize.py" "$root/source/long_summary.py"
cp "$study/source/"{study.py,study_trace.py,analyze.py} "$root/source/"
cp "$src/"{attention.py,compare.py,long_compare.py,qualification.py,summarize.py,run.sh,matrix.sh} "$root/source/"
for f in speed32.json speed8.json gsm8k.json; do ln -s "$previous/inputs/$f" "$root/inputs/"; done
for f in aime30.json aime30.sha256; do ln -s "$study/inputs/$f" "$root/inputs/"; done
ln -s "$previous/results/32k-b2-throughput/requests.json" "$root/ops/fixed-output-reference.json"
sed 's@/source/long_decode\.py@/source/compare.py@' "$previous/source/run-long.sh" > "$root/source/run-pair.sh"
sed 's@/source/long_decode\.py@/source/long_compare.py@' "$previous/source/run-long.sh" > "$root/source/run-positions.sh"
cd "$root"
sha256sum source/* > ops/source.sha256
sha256sum ops/fixed-output-reference.json inputs/{speed32.json,aime30.json,aime30.sha256} > ops/inputs.sha256
nvidia-smi --query-gpu=index,name,uuid,memory.total,power.limit,driver_version --format=csv > ops/hardware.csv
```

## Check the actual execution and run the pairs

```bash
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
export GDN_VERIFY_PREVIOUS_STUDY="$study"
python="${GDN_BENCH_PYTHON:-python3}"
bash source/run.sh extend-check extend clean
bash source/run.sh grouped-check grouped clean
bash source/run.sh grouped-poison grouped poison
CUDA_VISIBLE_DEVICES= "$python" -B source/summarize.py . --qualify
bash source/matrix.sh
```

The check starts from a frozen trajectory of the two archived 32K prompts and varies the planned accept lengths between one and four. The verify worker uses the real greedy acceptance rules. It retains any first divergence and continues with natural candidate proposals. The third run uses the grouped run's candidates and modifies only rejected positions. It checks subsequent accepted logits, cursors, FP32 checkpoints, conv state and valid ring records. GPU counters confirm that all eight target attention layers run the intended route in the real batch-2 Graph. The diagnostic validates each prefix against its live physical KV mapping and evaluates both attention kernels on the same Q/K/V. Counters, shadow attention, state inspection and candidate forcing are confined to qualification.

The throughput pair uses two uninterrupted 8,192-token outputs with no CUDA event instrumentation. A separate pair in reverse route order measures target verify using CUDA events. Throughput includes only scheduler commits during full-batch decode. The early and late windows use the first and last 1,024 generated positions. Output hashes and first differing positions are retained for natural generation.

The continuous run uses the prior 178-token AIME26 question 30 input and the same greedy forced length of 81,920. It compares the previous same-card extend receipt with the new grouped trajectory. Each milestone uses the same trailing 2,048-token scheduler window. CUDA events measure the GPU phases in those windows. Stream-packet timing is retained separately.

Each subprocess writes its own exit status. The matrix resumes past passed runs. Keep a failed attempt's files before retrying.
