# vLLM target-guided draft KV selection

The adapter pins vLLM 0.30.0, the V1 model runner, TP1, one native MTP layer and BF16 paged KV. Target and draft keep their own absolute slot maps. Draft attention reads at most 2,048 historical token positions per KV head, plus the current one or two private draft positions. Long requests keep 1,024 recent positions and rank 1,024 earlier positions in 128-token blocks. Key positions remain in absolute model coordinates for the causal mask.

1. The first prompt pass uses native attention. The ranking of older positions uses the last 64 draft queries once the prompt has been written into the draft cache.
2. The target layer copies post-RoPE query rows into a fixed device buffer. Target CUDA Graph replay carries out the copy. The padded autoregressive proposer supplies `token_indices_to_sample`, computed from the verified query end and actual rejected count. The hook uses this index to select the last forwarded accepted query and verifies that its absolute position equals the accepted history length minus one. Ling applies the loaded absorbed MLA key projection before scoring its cached keys.
3. Selection refreshes every 128 committed positions. Scoring uses the target's own cache and normalizes each guide query over its full causal history. Every draft-layer read maps the result through the separate draft page table. The target attention path continues to use its original full-history operation.
4. In vLLM 0.30.0 `FULL_DECODE_ONLY` captures the target forward and uses an eager MTP proposer. The indexing, ranking, and draft work is included in the timed wall-clock step. The implemented read path keeps the full physical draft cache available for later selection.

The experimental adapter checks actual indexed read counts in all three MTP steps and counts refreshes whose guide came from the accepted target row. Require a target refresh during the scored interval, an unchanged dense-decode count, and a full 2,048-token historical budget for every timed request and draft substep before admitting F timings. A short prompt that grows past the budget without a seeded draft-query ring raises an error. The experiment freezes 4,096 and 8,192 token prompts.

Run the portable checks in the pinned environment from this directory.

```bash
CUDA_VISIBLE_DEVICES='' python -B rift_audit.py
python -B rift_audit.py --cuda
```

The CPU check compares head-grouped block ranking against an independent dense causal softmax and covers acceptance and physical slot mapping. The CUDA option checks the BF16 sparse reader against explicitly gathered FP32 attention on the same positions. Both are separate from engine qualification and timing.
