# GPQA Diamond and LiveCodeBench, seed 1

This run uses the six frozen Table 1 AIME26 configurations. The source and configuration lock are checked on each host before starting a worker. For GDN the native per-token INT8 baseline is C128. For KDA it is R128. DAMP16 uses the frozen calibration and mask. The three LeapQuant configurations retain physical INT8 rank-4 W16, including NEXTN verification. The guided draft reads up to 2,048 historical positions and the target keeps its entire history.

| Task | Release | Cases | GDN longest prompt | KDA longest prompt |
|---|---|---:|---:|---:|
| GPQA Diamond | `gpqa_diamond`, train, `83022cefff930aea54f654c0b282e74b9eeda5c6` | 198 | 2,774 | 2,595 |
| LiveCodeBench | `release_v6`, test, `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, January 1 through April 6, 2025 | 182 | 1,766 | 1,788 |

The GPQA file matches the official Hugging Face Git blob `7589e3e467d69a1dceb126a60c4108d6d4f1d166`. The GPQA option permutation is fixed once per record. LiveCodeBench checks all six official LFS shard hashes before filtering. The matched slice has 112 AtCoder and 70 LeetCode problems. The judge uses upstream commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`, including public and hidden cases.

Official chat templates enable thinking. GDN sets the generation limit to 81,920 and the engine capacity to 84,736 for GPQA and 83,712 for LiveCodeBench. KDA keeps the original 262,144 context with the frozen YaRN override and uses `262144 - prompt_tokens - 512` per request. The seed is always 1 for formal generation.

GDN's FP32, INT8 and DAMP16 use the frozen Qwen sampler, which applies the presence penalty before temperature, top-k and top-p. GDN's LeapQuant ordinary path and KDA's ordinary paths use the historical SGLang PyTorch sampler. That path computes the top-p mask from the full distribution before intersecting it with top-k. NEXTN renormalizes top-k before top-p in target verification. The GDN GPQA NEXTN penalty is 1.5 on committed output and the causal proposal prefix for each verify position. LiveCodeBench sets it to zero. These historical sampler differences can affect token-level agreement.

## Reproduce

Use the original deployment environment and the source-run layout from the [Table 1 lock](../table1_leapquant_bf/TABLE1_CONFIG.lock.json). `BASE` refers to the deployment's project directory and `RUN` to a new private directory. Keep the downloaded data and the generated files outside the Git source tree.

```bash
python -B prepare_inputs.py gpqa "$GPQA_DIAMOND_CSV" "$RUN/data"
python -B prepare_inputs.py lcb "$PINNED_LCB_SHARDS" "$PINNED_LCB_TREE_JSON" "$RUN/data"
CUDA_VISIBLE_DEVICES="" python -B prepare_inputs.py encode "$MODEL" "$BASE" "$RUN" gpqa lcb
CUDA_VISIBLE_DEVICES="" python -B launch.py "$MODEL" "$BASE" "$RUN" "$SITE"
```

Use all assigned sites for a full matrix. GDN sites are `0` and `1`. KDA sites are `a`, `b`, and `c`. The default schedule generates GPQA and then LiveCodeBench. Jobs use the shared GPU leases. Each mode has an actual worker exit receipt, a manifest, and a distinct per-request result. Retrying with the same prepared files resumes valid sealed cases. `--tasks` and `--configs` restrict a recovery run.

The CPU judge runs on the GDN deployment with the exact official `lcb_runner` source extracted under `$JUDGE_RUN/judge/official` and its commit saved in `REVISION`. Copy `protocol.py`, `collect.py`, `gpqa_grade.py`, `judge.py`, and `lcb_sandbox_worker.py` to the judge's `judge/source` directory. Other sites only need `protocol.py`, `collect.py`, and `gpqa_grade.py` there. Keep `data/lcb-tests` on the judge host. The judge uses user, PID, network, IPC and UTS namespaces, readonly runtime and source, an empty GPU device view, and private temporary storage. Its native per-test timeout is six seconds.

```bash
CUDA_VISIBLE_DEVICES="" python -B "$JUDGE_RUN/judge/source/judge.py" "$JUDGE_RUN" --self-test
python -B sync_results.py "$PRIVATE_SITE_INVENTORY" "$MERGED_OUTPUT"
```

The private inventory supplies the existing SSH control socket, host, port, Python, model, site and run path for each peer and for the CPU judge. The scorer sends final code via standard input and binds each score to the exact raw result hash. With no SSH connection, workers still generate on the server, and grading resumes when the connection is restored. The collector records judge errors and leaves uncertain cases pending.

The primary outputs are `cases/<model>/<task>/<config>/<case>/1/result.json`, per-attempt files under `sites/<site>/attempts`, and merged `cases.csv` and `summary.json`. GPQA's `score.final.json` re-decodes the original tokens and accepts explicit final answer or option statements as well as single letters. Its original `score.json` records the runner's provisional extraction. LiveCodeBench's `score.json` contains the official judge result. Count unparseable final answers as invalid model answers, infrastructure failures as missing, and stop-at-limit separately. Report GPQA against 198 and LiveCodeBench against 182 after all rows are scored. Only on complete coverage does the summary label LiveCodeBench's success fraction pass@1. Full expected totals are 2,280 per model and 4,560 for both.
