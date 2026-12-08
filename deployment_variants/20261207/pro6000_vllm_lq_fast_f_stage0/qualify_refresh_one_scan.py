"""Qualify one-scan GDN target refresh on original BF16 paged cache storage."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

import torch


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "pro6000_vllm_lq"
sys.path.insert(1, str(BASELINE))
import rift_indices as legacy


PAGE = 544
HEADS = 16
KV_HEADS = 4
DIM = 256
SCORE_ATOL = 2e-7
SCORE_RTOL = 4e-5
CASES = (
    ("eight_k", 8192, None, "random"),
    ("partial_old_block", 8313, None, "random"),
    ("old_boundary_matches_gemm_tile", 9216, None, "random"),
    ("causal_boundary_inside_old_block", 8279, 7213, "random"),
    ("equal_full_blocks", 8192, None, "tied"),
    ("equal_full_blocks_and_tail", 8313, None, "tied"),
    ("highest_scoring_partial_tail", 8313, None, "tail_boost"),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def selection_hash(tensor):
    return sha256(tensor.detach().to(torch.int64).cpu().contiguous().numpy().tobytes()).hexdigest()


def native_keys(storage):
    # vLLM FlashAttention's [page, KV head, token, K || V] storage.
    return storage.transpose(1, 2).split(DIM, dim=-1)[0]


def fixture(length, position, mode, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    count = math.ceil(length / PAGE)
    pages = count + 5
    table = torch.randperm(pages, generator=generator, device="cuda", dtype=torch.int32)[:count]
    assert not torch.equal(table, torch.arange(count, device="cuda", dtype=torch.int32))
    storage = torch.randn((pages, KV_HEADS, PAGE, 2 * DIM), generator=generator,
                          device="cuda", dtype=torch.bfloat16)
    keys = native_keys(storage)
    query = torch.randn((1, HEADS, DIM), generator=generator, device="cuda", dtype=torch.bfloat16)
    if mode in ("tied", "tail_boost"):
        keys.zero_()
        query.zero_()
    if mode == "tail_boost":
        old = length - legacy.RECENT
        start = old - old % legacy.RANK_BLOCK
        tail = torch.arange(start, old, device="cuda")
        query[..., 0] = 4
        keys[table[tail // PAGE].long(), tail % PAGE, :, 0] = 24
    last = length - 1 if position is None else position
    positions = torch.tensor([last], device="cuda", dtype=torch.int64)
    return storage, (query, positions, keys, table, length, DIM ** -0.5)


def block_scores(token_scores):
    length = token_scores.shape[-1]
    starts = torch.arange(0, length, legacy.RANK_BLOCK, device=token_scores.device)
    sizes = (length - starts).clamp(max=legacy.RANK_BLOCK)
    padding = sizes.numel() * legacy.RANK_BLOCK - length
    padded = torch.nn.functional.pad(token_scores, (0, padding))
    return padded.view(KV_HEADS, -1, legacy.RANK_BLOCK).sum(-1) / sizes


def native_reference(inputs):
    """Observe actual legacy token scores without changing the CUDA rank operation."""
    scores = []
    old_top = legacy.top_remote_blocks

    def read_scores(token_scores):
        scores.append(token_scores)
        return old_top(token_scores)

    with patch.object(legacy, "top_remote_blocks", read_scores):
        indices = legacy.rank_remote(*inputs)
    [token_scores] = scores
    return indices, token_scores


def remap_storage(storage, inputs, seed):
    query, positions, keys, table, length, scale = inputs
    generator = torch.Generator(device="cuda").manual_seed(seed)
    permutation = torch.randperm(storage.shape[0], device="cuda", generator=generator)
    permuted = torch.empty_like(storage).index_copy_(0, permutation, storage)
    new_table = permutation[table.long()].to(table.dtype)
    assert not torch.equal(new_table, table)
    return query, positions, native_keys(permuted), new_table, length, scale


def change_future(storage, inputs, last, seed):
    query, positions, keys, table, length, scale = inputs
    # Clone the native base storage, retaining the physical strides of the
    # [page, token, KV head, channel] key view.
    changed = native_keys(storage.clone())
    future = torch.arange(last + 1, length, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows = torch.randn((future.numel(), KV_HEADS, DIM), generator=generator,
                       device="cuda", dtype=torch.bfloat16) * 24
    changed[table[future // PAGE].long(), future % PAGE] = rows
    return query, positions, changed, table, length, scale


def exact_rows(indices, length):
    return (indices.shape == (KV_HEADS, legacy.REMOTE) and indices.dtype in (torch.int64, torch.int32)
            and indices.is_cuda and bool(((indices >= 0) & (indices < length - legacy.RECENT)).all())
            and bool((indices[:, 1:] > indices[:, :-1]).all()))


def compare_scores(candidate, reference):
    assert candidate.shape == reference.shape and torch.isfinite(candidate).all()
    return dict(max_abs=(candidate.float() - reference.float()).abs().max().item(),
                max_relative=((candidate.float() - reference.float()).abs()
                              / reference.float().abs().clamp_min(1e-20)).max().item(),
                close=torch.allclose(candidate.float(), reference.float(), rtol=SCORE_RTOL, atol=SCORE_ATOL))


def timed(fn, inputs, calls, repeats):
    result = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(calls):
            fn(*inputs)
        torch.cuda.synchronize()
        result.append((time.perf_counter() - begin) * 1e3 / calls)
    return result


def check_case(rank, inputs, name):
    query, positions, keys, table, length, _ = inputs
    old = length - legacy.RECENT
    ref, original_token_scores = native_reference(inputs)
    selected, used = rank(*inputs, return_diagnostics=True)
    token_scores = used["token_scores"]
    numerical = compare_scores(token_scores, original_token_scores)
    blocked = compare_scores(block_scores(token_scores), block_scores(original_token_scores))
    expected_full = KV_HEADS * math.ceil(length / 4096)
    expected_tail = KV_HEADS if old % 4096 else 0
    scans = (used["paged_key_head_positions"] == KV_HEADS * length
             and used["staged_key_bytes"] == KV_HEADS * length * DIM * keys.element_size()
             and used["full_gemm_calls"] == expected_full and used["tail_gemm_calls"] == expected_tail
             and used["reused_old_logit_positions"] == old - old % 4096)
    valid = exact_rows(selected, length)
    equal = torch.equal(selected, ref)
    overlap = (selected[..., None] == ref[:, None, :]).any(-1).sum(-1).tolist()
    result = dict(fixture=name, history=length, query_position=positions.item(), old_tail=old % legacy.RANK_BLOCK,
                  query_shape=list(query.shape), cache_strides=list(keys.stride()), page_table=table.tolist(),
                  valid_selected_indices=valid, exact_selected_indices=equal, common_positions_per_head=overlap,
                  candidate_selection_sha256=selection_hash(selected), legacy_selection_sha256=selection_hash(ref),
                  token_score_comparison=numerical, block_score_comparison=blocked,
                  token_scores_bitwise_equal=torch.equal(token_scores, original_token_scores),
                  original_paged_key_head_positions=KV_HEADS * (length + old),
                  rank_diagnostics={key: int(value) for key, value in used.items() if key != "token_scores"})
    result["qualified"] = valid and equal and numerical["close"] and blocked["close"] and scans
    return result, selected


@torch.inference_mode()
def qualify(timing_repeats, timing_calls):
    import refresh_one_scan
    from refresh_one_scan import rank_remote

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    card = torch.cuda.get_device_properties(0)
    uuid = str(card.uuid)
    assert uuid.lower().removeprefix("gpu-") == "77ced253-a332-7481-b0a0-75d3237bf389"
    results, timing = [], None
    for seed, (name, length, position, mode) in enumerate(CASES, start=120):
        storage, inputs = fixture(length, position, mode, seed)
        assert inputs[2].stride() == (KV_HEADS * PAGE * 2 * DIM, 2 * DIM, PAGE * 2 * DIM, 1)
        result, selected = check_case(rank_remote, inputs, name)
        results.append(result)
        if name == "partial_old_block":
            remapped = remap_storage(storage, inputs, seed + 100)
            remap_result, remap_selected = check_case(rank_remote, remapped, "same_keys_in_new_physical_slots")
            remap_result["same_selection_as_original_slots"] = torch.equal(selected, remap_selected)
            remap_result["qualified"] &= remap_result["same_selection_as_original_slots"]
            results.append(remap_result)
            if timing_repeats:
                old = timed(legacy.rank_remote, inputs, timing_calls, timing_repeats)
                new = timed(rank_remote, inputs, timing_calls, timing_repeats)
                timing = dict(scope="isolated rank only, synchronized wall clock, not a model benchmark",
                              history=length, calls_per_repeat=timing_calls, repeats=timing_repeats,
                              legacy_ms_per_call=old, one_scan_ms_per_call=new,
                              legacy_median_ms=median(old), one_scan_median_ms=median(new))
        if name == "causal_boundary_inside_old_block":
            changed = change_future(storage, inputs, position, seed + 100)
            future_result, future_selected = check_case(rank_remote, changed, "large_values_in_masked_future")
            future_result["masked_future_did_not_change_selection"] = torch.equal(selected, future_selected)
            future_result["qualified"] &= future_result["masked_future_did_not_change_selection"]
            results.append(future_result)
    return dict(qualified=all(result["qualified"] for result in results),
                source_sha256=digest(Path(refresh_one_scan.__file__)),
                baseline_sha256=digest(Path(legacy.__file__)), qualifier_sha256=digest(Path(__file__)),
                uuid=uuid, gpu=card.name, compute_capability=list(torch.cuda.get_device_capability()),
                torch=torch.__version__, cuda=torch.version.cuda,
                score_tolerance=dict(atol=SCORE_ATOL, rtol=SCORE_RTOL),
                fixtures=results, rank_timing_diagnostic=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timing-repeats", type=int, default=0)
    parser.add_argument("--timing-calls", type=int, default=8)
    args = parser.parse_args()
    if args.timing_repeats < 0 or args.timing_calls < 1:
        parser.error("Timing repeats must be nonnegative and calls must be positive")
    result = qualify(args.timing_repeats, args.timing_calls)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.out)
    print("PASS" if result["qualified"] else "FAIL", "refresh one-scan CUDA qualification", args.out)
    if not result["qualified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
