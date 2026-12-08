"""Opt-in RIFT-F adapter for vLLM 0.30 MTP, TP1 and BF16 paged KV.

Target queries are copied by the target CUDA Graph. Selection and drafting
run in the proposer, outside that graph, and are part of the engine step.
The indexed draft read leaves both engines' cache writes unchanged.
"""

import inspect
import re
from functools import wraps
from hashlib import sha256

import torch

from rift_indexed_attention import indexed_attention
from rift_indices import (
    BUDGET,
    REMOTE,
    accepted_target_rows,
    next_refresh_length,
    paged_slots,
    rank_remote,
    visible_positions,
)


def _positions(tensor):
    # For text-only Qwen all mRoPE axes use the original token position.
    return tensor if tensor.ndim == 1 else tensor[0]


def _gqa_cache(layer):
    return layer.kv_cache.transpose(1, 2).split(layer.head_size, dim=-1)


def _mla_cache(layer):
    keys = layer.kv_cache.unsqueeze(2)
    return keys, keys[..., : layer.kv_lora_rank]


def _absorbed(query, layer):
    no_rope, rope = query.split((layer.qk_nope_head_dim, layer.qk_rope_head_dim), dim=-1)
    latent = torch.bmm(no_rope.transpose(0, 1), layer.W_UK_T).transpose(0, 1)
    return torch.cat((latent, rope), dim=-1)


class TargetGuided:
    def __init__(self, model):
        self.model = model
        last = 23 if model == "kda" else 31
        self.target_pattern = re.compile(rf"(?:^|\.)layers\.{last}(?:\.|$)")
        self.target = None
        self.target_queries = None
        self.runner = None
        self.stage = None
        self.proposer = None
        self.remote = {}
        self.due = {}
        self.rings = {}
        self.initial = 0
        self.refreshes = 0
        self.decode_reads = [0, 0, 0]
        self.history_budget_reads = [None, None, None]
        self.prefill_reads = 0
        self.dense_decode_reads = 0
        self.last_refresh = None
        self.last_refresh_indices = None
        self.last_read = None

    def receipt(self):
        last_refresh = self.last_refresh
        if self.last_refresh_indices is not None:
            selected = self.last_refresh_indices.detach().cpu().contiguous()
            last_refresh = dict(last_refresh, selected_shape=list(selected.shape),
                                selected_sha256=sha256(selected.numpy().tobytes()).hexdigest(),
                                selected_min=int(selected.min()), selected_max=int(selected.max()))
        return dict(budget=BUDGET, initial=self.initial, refreshes=self.refreshes,
                    decode_reads=self.decode_reads[:], prefill_reads=self.prefill_reads,
                    history_budget_reads=[0 if n is None else int(n.item())
                                          for n in self.history_budget_reads],
                    dense_decode_reads=self.dense_decode_reads,
                    target_layer=self.target.layer_name if self.target else None,
                    target_signal="post-RoPE last accepted target query",
                    last_refresh=last_refresh, last_read=self.last_read)

    def is_draft(self, layer):
        return (self.proposer is not None and
                layer.layer_name in self.proposer._draft_attn_layer_names)

    def capture_target(self, layer, query, metadata):
        if self.is_draft(layer) or not self.target_pattern.search(layer.layer_name):
            return
        if self.target is not None and self.target is not layer:
            raise RuntimeError("RIFT requires exactly one final target attention layer")
        self.target = layer
        if self.target_queries is None:
            assert self.runner is not None, "RIFT worker was not initialized"
            # Allocate at the first profile forward, before graph capture.
            size = self.runner.scheduler_config.max_num_batched_tokens
            self.target_queries = query.new_empty((size, *query.shape[1:]))
        if metadata is not None:
            n = metadata.num_actual_tokens
            self.target_queries[:n].copy_(query[:n])

    def target_table(self, requests):
        assert self.target is not None
        groups = self.runner.kv_cache_config.kv_cache_groups
        ids = [i for i, group in enumerate(groups) if self.target.layer_name in group.layer_names]
        if len(ids) != 1:
            raise RuntimeError(f"Cannot resolve target KV group for {self.target.layer_name}")
        return self.runner.input_batch.block_table[ids[0]].get_device_tensor(len(requests))

    def start(self, bound):
        self.proposer = bound["self"]
        if self.proposer.method != "mtp":
            raise RuntimeError("RIFT requires the native MTP proposer")
        if len(self.proposer._draft_attn_layer_names) != 1:
            raise RuntimeError("RIFT requires a single draft attention layer")
        cad = bound["common_attn_metadata"]
        count = cad.num_reqs
        self.requests = self.runner.input_batch.req_ids[:count]
        for pending in (self.remote, self.due, self.rings):
            for request in pending.keys() - self.runner.requests.keys():
                del pending[request]
        self.prompts = [self.runner.requests[rid].num_prompt_tokens for rid in self.requests]
        bounds = self.runner.input_batch.num_computed_tokens_cpu[:count].tolist()
        self.prefilling = [bound < prompt for bound, prompt in zip(bounds, self.prompts)]
        self.stage = None

        rejected = bound["num_rejected_tokens_gpu"]
        # The base proposer advances cad.seq_lens in place between stages.
        self.accepted_lengths = cad.seq_lens.clone() if rejected is None else cad.seq_lens - rejected
        if rejected is None:
            return
        candidates = [(row, rid) for row, rid in enumerate(self.requests)
                      if not self.prefilling[row] and rid in self.due]
        upper = cad.seq_lens_cpu_upper_bound
        if upper is not None:
            candidates = [(row, rid) for row, rid in candidates if upper[row] >= self.due[rid]]
        if not candidates:
            return
        # Transfer actual sequence lengths after acceptance, never optimistic
        # bounds. Only a possible refresh triggers this timed synchronization.
        lengths = self.accepted_lengths.tolist()
        due = [(row, rid) for row, rid in candidates if lengths[row] >= self.due[rid]]
        if not due:
            return
        if self.target_queries is None or bound["token_indices_to_sample"] is None:
            raise RuntimeError("RIFT target query for the accepted verification row is unavailable")
        query, position, _ = accepted_target_rows(
            self.target_queries, _positions(bound["target_positions"]),
            bound["token_indices_to_sample"], cad.query_start_loc, cad.seq_lens, rejected,
        )
        keys, _ = _mla_cache(self.target) if self.model == "kda" else _gqa_cache(self.target)
        assert keys.dtype == query.dtype == torch.bfloat16
        table = self.target_table(self.requests)
        for row, rid in due:
            signal = query[row : row + 1]
            if self.model == "kda":
                signal = _absorbed(signal, self.target)
            self.remote[rid] = rank_remote(signal, position[row : row + 1],
                                           keys, table[row], lengths[row], self.target.impl.scale)
            self.due[rid] = next_refresh_length(lengths[row], self.due[rid])
            self.refreshes += 1
            self.last_refresh_indices = self.remote[rid]
            self.last_refresh = dict(history=lengths[row], source="target", selected=REMOTE,
                                     query_position=lengths[row] - 1,
                                     target_layer=self.target.layer_name)

    def observe_prefill(self, layer, query, keys, cad):
        starts = cad.query_start_loc_cpu.tolist()
        positions = _positions(self.proposer._get_positions(cad.num_actual_tokens))
        for row, rid in enumerate(self.requests):
            if not self.prefilling[row] or rid in self.remote or self.prompts[row] <= BUDGET:
                continue
            first, last = starts[row : row + 2]
            if last <= first:
                continue
            prompt = self.prompts[row]
            start = int(positions[first].item())
            lo = max(start, prompt - 64)
            hi = min(start + last - first, prompt)
            if hi <= lo:
                continue
            if rid not in self.rings:
                self.rings[rid] = (query.new_empty((64, *query.shape[1:])), 0)
            ring, written = self.rings[rid]
            assert lo - (prompt - 64) == written, "Gapped draft prefill query ring"
            ring[written : written + hi - lo].copy_(query[first + lo - start : first + hi - start])
            written += hi - lo
            self.rings[rid] = (ring, written)
            if hi == prompt:
                assert written == 64
                guide = _absorbed(ring, layer) if self.model == "kda" else ring
                pos = torch.arange(prompt - 64, prompt, device=guide.device)
                self.remote[rid] = rank_remote(guide, pos, keys, cad.block_table_tensor[row],
                                               prompt, layer.impl.scale)
                self.due[rid] = next_refresh_length(prompt)
                self.initial += 1
                del self.rings[rid]

    def sparse(self, layer, query, keys, values, metadata):
        if self.stage is None or not self.is_draft(layer):
            return None
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
            raise RuntimeError("RIFT adapter requires the native eager MTP proposer")
        if self.target is None:
            raise RuntimeError("RIFT did not observe the final target attention layer")
        assert keys.data_ptr() != self.target.kv_cache.data_ptr(), "Shared target/draft KV unsupported"
        cad, step = self.stage
        if step == 0 and any(self.prefilling):
            self.observe_prefill(layer, query, keys, cad)
            self.prefill_reads += 1
            if not all(self.prefilling):
                self.dense_decode_reads += 1
            # The first prefill attention pass reads all prior prompt tokens.
            return None
        if any(n > BUDGET and rid not in self.remote for rid, n in zip(self.requests, self.prompts)):
            if any(self.prefilling):
                self.prefill_reads += 1
                return None
            raise RuntimeError("RIFT draft selection was unavailable for a decoded request")

        seq_lens = cad.seq_lens
        if step == 0:
            # The first packed proposal pass sees an accepted target prefix
            # followed by masked, rejected padding. The indexed kernel uses
            # each query's absolute position to mask the latter and all future
            # slots. For the sampled query, the newest accepted key is visible.
            history = seq_lens = self.accepted_lengths
        else:
            history = seq_lens - step
            torch._assert_async((history == self.accepted_lengths).all(),
                                "RIFT draft stage changed the accepted prefix length")
        has_selection = torch.tensor([rid in self.remote for rid in self.requests],
                                     device=query.device)
        torch._assert_async(((history <= BUDGET) | has_selection).all(),
                            "RIFT requires an initialized history ranking")
        placeholder = torch.zeros((keys.shape[2], REMOTE), dtype=torch.long, device=query.device)
        old = torch.stack([
            self.remote.get(rid, placeholder) for rid in self.requests
        ])
        logical = visible_positions(history, seq_lens, old).contiguous()
        physical = paged_slots(cad.block_table_tensor, logical, keys.shape[1]).contiguous()
        historical = ((logical >= 0) & (logical < history[:, None, None])).sum(-1)
        torch._assert_async((historical == history.clamp(max=BUDGET)[:, None]).all())
        torch._assert_async(((logical < 0) | (physical >= 0)).all())
        tokens = metadata.num_actual_tokens
        positions = _positions(self.proposer._get_positions(tokens)).contiguous()
        arange = torch.arange(tokens, device=query.device, dtype=cad.query_start_loc.dtype)
        request = torch.searchsorted(cad.query_start_loc[1:], arange, right=True).contiguous()
        if self.model == "kda":
            query = _absorbed(query[:tokens], layer)
        else:
            query = query[:tokens]
        result, _ = indexed_attention(query, keys, values, logical, physical, positions,
                                      request, layer.impl.scale)
        self.decode_reads[step] += 1
        full_budget_requests = (historical == BUDGET).all(-1).sum()
        if self.history_budget_reads[step] is None:
            self.history_budget_reads[step] = full_budget_requests
        else:
            self.history_budget_reads[step].add_(full_budget_requests)
        self.last_read = dict(step=step, requests=len(self.requests), indexed_width=logical.shape[-1],
                              kv_heads=logical.shape[1], grid_rows=tokens)
        return result


def install_target_guided(model, budget):
    """Install hooks before building a single vLLM engine and return a receipt reader."""
    import vllm
    from vllm import envs
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if vllm.__version__ != "0.30.0" or budget != BUDGET or model not in ("gdn", "kda"):
        raise ValueError("RIFT adapter requires vLLM 0.30.0 and its fixed 2048-token budget")
    if envs.VLLM_USE_V2_MODEL_RUNNER is not False:
        raise RuntimeError("RIFT test requires VLLM_USE_V2_MODEL_RUNNER=0 for every compared strategy")
    state = TargetGuided(model)
    init = GPUModelRunner.__init__
    propose = SpecDecodeBaseProposer.propose
    metadata = SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata
    signature = inspect.signature(propose)

    @wraps(init)
    def traced_init(self, *args, **kwargs):
        state.runner = self
        return init(self, *args, **kwargs)

    @wraps(propose)
    def traced_propose(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        state.start(bound.arguments)
        try:
            return propose(self, *args, **kwargs)
        finally:
            state.proposer = state.stage = None

    @wraps(metadata)
    def traced_metadata(self, common_attn_metadata, draft_index=0):
        if state.proposer is self:
            state.stage = (common_attn_metadata, draft_index)
        return metadata(self, common_attn_metadata, draft_index)

    GPUModelRunner.__init__ = traced_init
    SpecDecodeBaseProposer.propose = traced_propose
    SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata = traced_metadata

    if model == "kda":
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention

        original = MLAAttention.forward_impl

        @wraps(original)
        def mla(self, q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *args, **kwargs):
            state.capture_target(self, q, attn_metadata)
            if state.is_draft(self) and attn_metadata is not None:
                if any(arg is not None for arg in args) or any(v is not None for v in kwargs.values()):
                    raise RuntimeError("F only supports BF16 native MLA output")
                result = state.sparse(self, q, *_mla_cache(self), attn_metadata)
                if result is not None:
                    self._v_up_proj(result, out=output[: len(result)])
                    return output
            return original(self, q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *args, **kwargs)

        MLAAttention.forward_impl = mla
    else:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.v1.attention.backends.flashinfer import FlashInferImpl
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        def hook(backend):
            original = backend.forward

            @wraps(original)
            def gqa(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
                state.capture_target(layer, query, attn_metadata)
                if state.is_draft(layer) and attn_metadata is not None:
                    if (layer.attn_backend.forward_includes_kv_cache_update or
                            any(arg is not None for arg in args) or
                            any(v is not None for v in kwargs.values())):
                        raise RuntimeError("F requires separate BF16 native GQA cache writes")
                    result = state.sparse(layer, query, *_gqa_cache(layer), attn_metadata)
                    if result is not None:
                        output[: len(result)].copy_(result)
                        return output
                return original(self, layer, query, key, value, kv_cache, attn_metadata,
                                output, *args, **kwargs)

            backend.forward = gqa

        for backend in (TritonAttentionImpl, FlashInferImpl, FlashAttentionImpl):
            hook(backend)
    return state.receipt
