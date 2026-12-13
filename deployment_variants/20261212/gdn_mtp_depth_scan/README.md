# Qwen3.5-9B fixed NEXTN depth sweep on Shanghai RTX 4090

This experiment uses the deployment that finished the 81,920-token run at
`gdn-replay-draft-extend-long-20261212`. The archived source hashes, the local
project Git head and the hashes of the active SGLang overlay are saved in
`ops/`. The k=3 run loads the same target and draft attention wrappers from
the archived source. The other depths use the same kernels with the captured
width set to k+1. All speculative runs use full history, BF16 KV, FP32 GDN
ReplaySSM, and 32-way grouped Split-KV for target verify and draft extend.
k=0 uses the engine's ordinary native FP32 recurrent state path.

The circular ReplaySSM implementation requires at least two verify windows
in a power-of-two ring. Depths up to 7 use the original 16 slots. If depth 8
is required, its nine-position verify window uses 32 slots and is identified
separately in the results. The mask excludes internal Triton tile padding
from KV writes, sampling and submitted token counts.

## Reproduce

Create a fresh directory on the original GPU host and copy the source files.
The normal driver checks each initial depth first. It reads its qualification
receipt before scheduling formal timings.

```bash
prior=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-long-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-mtp-depth-scan-new
src=deployment_variants/20261212/gdn_mtp_depth_scan
mkdir -p "$root"/{source,ops,logs,results,cache}
for p in runtime inputs models; do ln -s "$prior/$p" "$root/$p"; done
ln -s "$prior/results/winner" "$root/long-reference"
cp "$prior"/source/{attention.py,trace_rounds.py,runner.py,launch.sh} "$root/source/"
cp "$prior/source/draft_path.py" "$root/source/draft_path_qualified.py"
cp deployment_variants/20261212/gdn_replay_draft_extend_split/draft_path.py "$root/source/"
cp "$src"/{entry.py,check_depth.py,run.sh,drive.py,summarize.py,shared_logits.py,report_depth.py} "$root/source/"
cd "$root"
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
sha256sum source/* > ops/scan-sources.sha256
python3 -B -u source/drive.py "$PWD" qual
python3 -B -u source/drive.py "$PWD" timing
```

The initial sweep runs 16 prompts at each length, three complete repeats at
each depth, on one GPU with one active request. When the repeated aggregate
k=6/k=4 change is within its observed repeat spread, the driver runs two
additional repeats of those two depths at
that length. A stable k=6 win adds k=5,7,8 at the affected length. Extra repeats
inform the follow-up choice. The primary table compares the first three complete
repeats on the same prompt cohort. Separate stage diagnostics use the first
four prompts per length.

Recompute the tables after the workers exit using these commands.

```bash
python3 -B source/summarize.py "$PWD"
CUDA_VISIBLE_DEVICES= "${GDN_BENCH_PYTHON:-python3}" -B source/shared_logits.py "$PWD"
python3 -B source/report_depth.py "$PWD"
```

The exact prompt IDs, token hashes, natural stopping rules and effective launch
arguments are recorded with the workers. The main throughput uses output after
the first nonempty streaming packet, as in the existing SPEED-Bench runner.
Scheduler rounds give actual commits, round wall time and acceptance histograms.
The fixed-chain probes compare common-position logits against native decode and
the archived k=3 kernels. They explicitly exercise forced rejection separately
from natural greedy output. Raw logits, output token IDs and server logs remain
in the independent run directory.
