"""Read indexed MLA KV only for rows the single-layer Ling MTP samples."""

from contextlib import ExitStack, contextmanager

import torch

import fast_rift


@contextmanager
def install(*, shadow=False):
    """Keep native projections/KV writes and compact the sparse readout alone."""
    from unittest.mock import patch

    from vllm.forward_context import get_forward_context
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    first_pass = SpecDecodeBaseProposer.set_inputs_first_pass
    forward = fast_rift.FastTargetGuided.forward
    sparse = fast_rift.FastTargetGuided.sparse
    indexed_attention = fast_rift.indexed_attention
    receipt = fast_rift.FastTargetGuided.receipt
    active = None

    def capture_sample_rows(proposer, *pos, **kw):
        result = first_pass(proposer, *pos, **kw)
        proposer._experiment_sample_rows = result[1]
        return result

    def prepare(state, call, pos, kw):
        if state.model == "kda" and state.stage is not None and state.uniform_verify:
            meta, current = state.stage
            rows = len(state.requests)
            if current == 0 and meta.num_actual_tokens == rows * 4 and meta.block_table_tensor.shape[0] == rows:
                sample = state.proposer._experiment_sample_rows
                assert sample.shape == (rows,) and sample.device == state.accepted_lengths.device
                if not hasattr(state, "_sampled"):
                    state._sampled = {}
                    state._sampled_counts = torch.zeros(5, dtype=torch.int64, device=sample.device)
                if rows not in state._sampled:
                    state._sampled[rows] = (torch.empty_like(sample, dtype=torch.long),
                                           torch.arange(rows, device=sample.device, dtype=torch.long))
                saved, request_ids = state._sampled[rows]
                saved.copy_(sample)
                torch._assert_async((saved.div(4, rounding_mode="floor") == request_ids).all(),
                                    "Ling MTP needs one sampled row from each request's own packed slot")
        return forward(state, call, pos, kw)

    def readout(state, layer, query, keys, values, meta):
        nonlocal active
        if (state.active_buffers is None or state.model != "kda" or state.active_buffers[1] != 0
                or getattr(state, "_stage0_force_full", False)):
            return sparse(state, layer, query, keys, values, meta)
        [name] = state.proposer._draft_attn_layer_names
        assert layer.layer_name == name and state.proposer.num_speculative_tokens == 3
        slots = get_forward_context().slot_mapping[name]
        assert query.shape[0] == slots.shape[0] == 4 * len(state.requests)
        assert active is None
        active = state, slots
        try:
            return sparse(state, layer, query, keys, values, meta)
        finally:
            active = None

    def read_selected(query, keys, values, logical, physical, positions, requests,
                      scale, *, compensate=False):
        if active is None:
            return indexed_attention(query, keys, values, logical, physical, positions, requests,
                                     scale, compensate=compensate)
        state, slots = active
        n = len(state.requests)
        selected, request_ids = state._sampled[n]
        assert keys.shape[-2:] == (1, 576) and values.shape[-2:] == (1, 512)
        assert query.shape == (4*n, 16, 576) and compensate
        result, lse = indexed_attention(query.index_select(0, selected), keys, values,
                                        logical, physical, positions.index_select(0, selected),
                                        request_ids, scale, compensate=True)
        if shadow:
            reference, reference_lse = indexed_attention(query, keys, values, logical, physical,
                                                        positions, requests, scale, compensate=True)
            torch._assert_async((reference.index_select(0, selected) == result).all(),
                                "Sampled-row MLA output differs from the same original query and KV")
            torch._assert_async((reference_lse.index_select(0, selected) == lse).all(),
                                "Sampled-row MLA normalization differs")
            state._sampled_counts[4].add_(n)
        # The native MLA KV update has already consumed the full slot map.
        # Restore the original packed layout for V projection and the MTP
        # block. The proposer gathers the same rows for logits and next h.
        out = result.new_zeros((4*n, *result.shape[1:]))
        out.index_copy_(0, selected, result)
        state._sampled_counts[0].add_(1)
        state._sampled_counts[1].add_(slots.numel())
        state._sampled_counts[2].add_((slots >= 0).sum())
        state._sampled_counts[3].add_(n)
        return out, lse

    def receipts(state):
        output = receipt(state)
        names = ("stage0_forwards", "packed_write_slots", "valid_write_slots", "read_query_rows", "exact_shadow_rows")
        counters = state._sampled_counts.tolist() if hasattr(state, "_sampled_counts") else [0] * len(names)
        output["sampled_stage0"] = dict(zip(names, counters), shadow=shadow)
        return output

    with ExitStack() as stack:
        stack.enter_context(patch.object(SpecDecodeBaseProposer, "set_inputs_first_pass", capture_sample_rows))
        stack.enter_context(patch.object(fast_rift.FastTargetGuided, "forward", prepare))
        stack.enter_context(patch.object(fast_rift.FastTargetGuided, "sparse", readout))
        stack.enter_context(patch.object(fast_rift.FastTargetGuided, "receipt", receipts))
        stack.enter_context(patch.object(fast_rift, "indexed_attention", read_selected))
        yield
