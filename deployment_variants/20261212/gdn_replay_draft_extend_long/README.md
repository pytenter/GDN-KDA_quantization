# GDN continuous decode with grouped draft extension

Rerun the archived AIME26 question 30 protocol on the same Shanghai RTX 4090. Target verify and draft extension both use 32-way grouped Split-KV with FP32 partials and merge. The proposal Graph, BF16 KV, full draft and target history, FP32 ReplaySSM ring, and original input remain on the archived protocol. The input contains 178 tokens and the greedy pressure test generates 81,920 output tokens continuously with EOS ignored.

## Reproduce

```bash
old=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-kv-tune-20261212
qualified=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-split-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-replay-draft-extend-long-new
src=deployment_variants/20261212/gdn_replay_draft_extend_long
mkdir -p "$root"/{source,analysis,ops,logs,results,cache}
for part in runtime models inputs; do ln -s "$old/$part" "$root/$part"; done
ln -s "$old/results/winner" "$root/results/capture"
ln -s "$old/long-summary.json" "$root/old-long-summary.json"
cp "$old"/ops/{hardware.csv,weight-shards.json} "$root/ops/"
cp "$old"/source/{analyze.py,attention.py,capture.py,compare.py,launch.sh,long_decode.py,qualification.py,runner.py,stages.py,study.py,study_trace.py,trace_rounds.py} "$root/source/"
cp "$qualified/source/draft_path.py" "$root/source/"
cp "$src"/{entry.py,run.sh} "$root/source/"
cp "$src/compare_runs.py" deployment_variants/20261212/gdn_replay_kv_tune/reduce_long.py "$root/analysis/"
cd "$root"
sha256sum source/* > ops/source.sha256
sha256sum analysis/*.py > ops/analysis-source.sha256
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
bash source/run.sh
for f in results/winner-nodes.*.nsys-rep; do
    nsys export --type=sqlite --output="${f%.nsys-rep}.sqlite" "$f"
done
python="${GDN_BENCH_PYTHON:-python3}"
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/source" "$python" -B analysis/reduce_long.py "$PWD" grouped-32 --draft-route grouped
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/source" "$python" -B analysis/compare_runs.py "$PWD"
```

The reducer uses complete rounds in the last 2,048 output tokens before each milestone at 10,240, 40,960 and 81,920. It skips profiled rounds, their guard bands and a final round clipped by the exact output cap. The three Nsight ranges independently verify the draft scan and merge launches. It writes the wall rounds, the separate GPU rounds, full decode receipts, and comparisons against the archived continuous 32-way target run with ordinary draft extension.
