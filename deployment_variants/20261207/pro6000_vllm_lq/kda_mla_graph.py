"""Causal width-four target attention from vLLM's native Triton MLA decode.

The KDA recurrent-state implementation is independent of this adapter. The
adapter changes only the paged attention metadata for a packed verification
batch. Each query uses its own causal prefix of the original BF16 target KV.
"""

from dataclasses import replace
from functools import wraps
import re

import torch


WIDTH = 4
_FINAL_MLA = re.compile(r"(?:^|\.)layers\.23(?:\.|$)")


def causal_decode_rows(block_table, seq_lens, query_starts, query_count):
    """Flatten the packed query rows without cloning the underlying cache.

    vLLM's seq_lens includes the entire scheduled query block. The first
    query uses the pre-existing prefix plus itself, the last query can see
    the entire block. Trailing graph padding uses the reserved null page.
    """
    assert block_table.ndim == 2 and block_table.shape[0] == seq_lens.numel()
    assert query_starts.numel() == seq_lens.numel() + 1 and seq_lens.numel() > 0
    token = torch.arange(query_count, dtype=query_starts.dtype, device=query_starts.device)
    request = torch.searchsorted(query_starts[1:].contiguous(), token, right=True)
    active = request < seq_lens.numel()
    req = request.clamp_max(seq_lens.numel() - 1)
    end = query_starts.index_select(0, req + 1)
    inclusive_prefix = seq_lens.index_select(0, req) - (end - token - 1)
    # The split-KV normalizer requires a non-empty sequence, even for a
    # shape-padding output that the scheduler discards.
    lengths = torch.where(active, inclusive_prefix.clamp_min(1), 1).to(seq_lens.dtype)
    pages = block_table.index_select(0, req).masked_fill(~active[:, None], 0)
    return pages, lengths, active


def install_causal_mla_graph():
    """Install on the pinned Ling MTP run and return a runtime receipt reader."""
    import vllm
    from vllm import envs
    from vllm.model_executor.layers.attention.mla_attention import QueryLenSupport
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.mla import triton_mla as native
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    if vllm.__version__ != "0.30.0" or envs.VLLM_USE_V2_MODEL_RUNNER is not False:
        raise RuntimeError("Causal MLA graph adapter requires vLLM 0.30.0 V1")

    # Allocate outside any graph so the monotonic value survives replay.
    rounds = torch.zeros((), dtype=torch.int64, device="cuda")
    last_prefixes = torch.zeros((WIDTH,), dtype=torch.int32, device="cuda")
    last_target_layer = None
    compiled_queries = set()
    original_support = native.TritonMLAMetadataBuilder.get_cudagraph_support
    original_init = native.TritonMLAMetadataBuilder.__init__
    original_forward = native.TritonMLAImpl.forward_mqa

    def supported(config):
        spec = config.speculative_config
        parallel = config.parallel_config
        return (spec is not None and spec.method == "mtp" and spec.num_speculative_tokens == WIDTH - 1
                and not spec.parallel_drafting and parallel.tensor_parallel_size == 1
                and parallel.decode_context_parallel_size == 1
                and parallel.prefill_context_parallel_size == 1)

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        # The metadata builder and forward checks below enforce this contract.
        if supported(vllm_config) and not getattr(kv_cache_spec, "non_causal_multi_token_decode", False):
            return AttentionCGSupport.UNIFORM_BATCH
        return original_support(vllm_config, kv_cache_spec)

    @wraps(original_init)
    def init(self, kv_cache_spec, layer_names, vllm_config, device):
        if not supported(vllm_config) or getattr(kv_cache_spec, "non_causal_multi_token_decode", False):
            raise RuntimeError("Causal MLA graph adapter requires TP1 causal MTP with three draft tokens")
        original_init(self, kv_cache_spec, layer_names, vllm_config, device)
        assert self.reorder_batch_threshold == WIDTH

    def reserve_workspace(self):
        if is_workspace_manager_initialized():
            rows = self.vllm_config.scheduler_config.max_num_seqs * WIDTH
            splits = native._compute_num_kv_splits(self.model_config.max_model_len,
                                                    current_platform.num_compute_units())
            current_workspace_manager().get_simultaneous(
                ((rows, self.num_heads, splits, self.mla_dims.kv_lora_rank + 1), torch.float32),
            )

    @wraps(original_forward)
    def forward(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        nonlocal last_target_layer
        if attn_metadata.max_query_len <= 1:
            return original_forward(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        assert attn_metadata.causal and attn_metadata.decode is not None
        assert self.dcp_world_size == 1 and not self.is_sparse
        assert kv_c_and_k_pe_cache.dtype == torch.bfloat16
        count = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
        dec = attn_metadata.decode
        starts = attn_metadata.query_start_loc[: attn_metadata.num_decodes + 1]
        table, lengths, live = causal_decode_rows(dec.block_table, dec.seq_lens, starts, count)
        local = replace(dec, block_table=table, seq_lens=lengths)
        single = replace(attn_metadata, decode=local, max_query_len=1,
                         num_decodes=count, num_decode_tokens=count)
        output, lse = original_forward(self, q, kv_c_and_k_pe_cache, single, layer)
        if attn_metadata.max_query_len == WIDTH and _FINAL_MLA.search(layer.layer_name):
            rounds.add_(1)
            last_prefixes.copy_(lengths[:WIDTH])
            last_target_layer = layer.layer_name
            compiled_queries.add(count)
        # Graph-padded rows have no original sequence, even though the
        # native kernel used the reserved null page to keep its reduction finite.
        output.masked_fill_(~live[:, None, None], 0)
        if lse is not None:
            lse.masked_fill_(~live[:, None], -torch.inf)
        return output, lse

    native.TritonMLAMetadataBuilder.query_len_support = QueryLenSupport.UNIFORM
    native.TritonMLAMetadataBuilder.get_cudagraph_support = get_cudagraph_support
    native.TritonMLAMetadataBuilder.__init__ = init
    native.TritonMLAMetadataBuilder._reserve_attn_logits_workspace = reserve_workspace
    native.TritonMLAImpl.forward_mqa = forward

    def receipt():
        return dict(backend="TRITON_MLA", layout="causal_per_query_full_paged_kv",
                    width=WIDTH, target_layer=last_target_layer, rounds=int(rounds.item()),
                    first_request_prefixes=last_prefixes.tolist(), query_shapes=sorted(compiled_queries))

    return receipt
