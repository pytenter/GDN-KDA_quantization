# PRO 6000 vLLM 4K / 8K decode matrix

This experiment uses the existing PRO 6000 Blackwell Server Edition environment,
vLLM 0.30.0, TileLang 0.1.12 and the author plugin at
`cd137e74928ce7284aef087233a390360d3ff073`. All arms use TP1, BF16 weights and
BF16 attention KV. FP32 and LQ refer to the target recurrent state.

Use the existing `$PRO6000_ASSETS` environment and model
assets. The new runner pins vLLM's V1 GPU model runner for every arm. Ling uses
the same Triton BF16 MoE backend in every arm. Qwen and Ling use independently
tokenized, hash-checked 4,096-token and 8,192-token inputs from their frozen
prompt order. Ling's 8K inputs retain the same closing template as its existing
4K inputs. They are built from the frozen token archive and the derived 4K
tokens are rehashed against the original ledger.

Ling generally uses a shared 40 GiB vLLM KV budget. The original automatic pool leaves
insufficient space for the author's per-slot W16 buffers, which are allocated
after vLLM sizes its pools. At 8K and batch 256, the 40 GiB B/F allocation
provided 5,201 pages and required at least 5,377. The retry uses 42 GiB for
all six arms at this shape. All paired arms use the same budget. Capacity
observations apply to this deployment and its full draft KV allocation.

## Execution

From the experiment checkout on the PRO 6000 server:

```bash
task=deployment_variants/20261207/pro6000_vllm_lq
out=run/pro6000_vllm_lq_20261207
bash "$task/launch.sh" "$out" probes
bash "$task/launch.sh" "$out" early-256
bash "$task/launch.sh" "$out" recover-kda
bash "$task/launch.sh" "$out" formal
$PRO6000_ASSETS/env/vllm/bin/python -B "$task/matrix.py" "$out" --summary
```

The launcher serializes GPU work. An interrupted run can resume with the same
output directory. Existing successful receipts with an actual full batch and
64 graph replays are reused. Failed or interrupted runs retain their own
attempt directories and logs.

In the formal timed section, each request is present for 64 consecutive
decode rounds and the target advances one to four tokens. Decode throughput
counts committed tokens. The graph check covers the target full batch. On
this vLLM version, the draft runs eager under `FULL_DECODE_ONLY` for both B
and F. Prefill, graph capture, the request fan-in and warmup occur before
the timing interval, with synchronization at both boundaries.

## Execution and numerical evidence

- `gdn_verify.py` keeps the native candidate slot indexing and accepted
  prefix selection. It executes the original author's step and flush at
  each candidate. Whole-slot float reconstruction is limited to the original
  prefill path. The adapter copies packed state and pending window records.
- `ling_kda.py` connects Ling's original bounded gate and causal convolution
  to the author's KDA step and flush. See [Ling's gate and layout](LING_ADAPTER.md).
- `kda_mla_graph.py` expands each four-position Ling target query into a native
  Triton MLA decode row with its own causal prefix length and the original
  target page table. Both Ling B and F use this target attention adapter for
  FP32 and LQ. `measure_kda.py` checks replay counts, row shape, and causal
  prefix lengths in `target_mla_graph.json`. Ling A uses native single-token
  MLA with the same target KV format.
- `qualify_gdn_verify.py` tests both models' recurrent arithmetic at the
  fixed tensor level, W16 boundaries, rejection and accepted-state continuation.
- `check_engine_replay.py` compares the ordinary and speculative model
  paths on the same generated token prefix. It records target log probabilities
  exposed by vLLM and the first divergence. See [the model replay protocol](ENGINE_REPLAY.md).
- `rift_vllm.py` connects the draft reads to the per-head selected KV indices.
  The initial choice uses draft queries. Subsequent refreshes use the target
  query at the last accepted verification position. The target retains
  full-history attention. The draft also retains its physical paged cache
  for future block selection and writes at original absolute positions.
  An F point requires actual indexed reads at all three draft steps and an
  observed target-guided refresh in the timing window.
- The B diagnostic records the actual draft attention sequence lengths for
  each proposal stage. Formal B records the starting history range derived
  from each request's prompt and committed positions. It leaves the native
  MTP path free of the diagnostic probe.

Each admitted attempt retains `manifest.json`, `timing.json`, `exit.json`
and a worker log. The qualification directory retains numerical and path
evidence, with extra per-call records in the diagnostic attempts. The
matrix summary retains each planned row and marks missing timings and
failures. Three valid repetitions are required for a published median or
paired ratio.

The archived GDN 4K ordinary measurements are reproducible with
`python3 results/gdn_pro6000_4k/recompute.py`. Their inputs are shared with
the new experiment. Their shorter context limit and original runner may
differ from the matched six-arm regime, so the new matrix keeps its own
measurements and repeat identities.
