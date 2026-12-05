# Ling DIRECT_F · KV-only draft prefill

This experiment uses the single-layer Ling MLA draft and the archived DIRECT_F target. For the first four 8,192-token prompt chunks, the original draft projections and RoPE feed the original SGLang KV store. The unified draft attention is bypassed after that store. The provisional model output keeps its native shape with a zero attention result. The MTP worker, including its downstream computation on these discarded intermediate results, retains its original call and tensor interfaces. The final prompt chunk and all decode and verification steps use the archived path.

The benchmark runs the original and KV-only policies on the same RTX 4090 with all 16 input IDs and token hashes from the previous SPEED-Bench 32K cohort. Each engine uses the original CUDA Graph settings and a separate warm-up. The cuGraph state applies to decode and target verification. The prefill policy changes on the same prefill path used for both arms.

## Qualification and timing

Each qualification run compares all five chunks' original stored BF16 latent and RoPE bytes in logical order, then checks the first RIFT selection, the actual four candidate IDs, and the tokens accepted by the target and committed by the scheduler. The comparison explicitly checks that only the optimized arm skips the four early attention calls and that the final chunk performs a native single-query attention call. It also compares the complete 32-token short decode outputs. The full 1,024-token-cap runs start after this gate. Qualification instrumentation is disabled during formal timing.

## Reproduce

Use the archived DIRECT_F deployment selected for the original RTX 4090 and the same runtime variables from the earlier SPEED-Bench run. Copy this directory's Python and shell files into the independent remote run directory.

```bash
cd "$isolated_run"
cp -a "$original_speedbench"/{source,launch.sh,fixed_prompts.json,prior_F_manifest.json,prompts.jsonl,dataset.json} ./
cp kvonly.py source/
python3 prepare_variant.py source/
bash launch_variant.sh "$PWD" "$original_speedbench"
```

Collect the completed attempts over the existing SSH connection. Run locally from this variant directory.

```bash
mkdir -p "$collected_run"
ssh "$node" "cd '$isolated_run' && python3 -" < collect_results.py |
    tar -xz -C "$collected_run"
python3 summarize.py "$collected_run" "$original_speedbench_local"
```

`qualification.json` and per-prompt audit files carry exact-equality evidence. `timing.csv`, `paired.jsonl` and `summary.json` carry the formal results. `manifest.json` records the fixed input, source hashes and actual graph route. The exporter retains raw token output locally for comparison.

The earlier [DIRECT_F deployment entry](../kda_direct_speedbench/) supplies the hashed SPEED-Bench overlay and original runner. The [published comparison](../../../results/kda_kvonly_prefill/) can be recomputed without model weights or a GPU.
