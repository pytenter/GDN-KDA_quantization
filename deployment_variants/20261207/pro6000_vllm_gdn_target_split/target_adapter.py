"""Target-only GDN four-position grouped split-KV on pinned vLLM V1.

Install this hook before the F draft selector. Its wrapper will then retain
the post-RoPE target query before delegating here. Native FlashAttention still
writes BF16 KV and handles prefill, ordinary decode, and every draft forward.
"""

from functools import wraps
import re

import torch
import triton
import triton.language as tl


LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
WIDTH = 4
SPLITS = 16
TARGET_NAME = re.compile(r"(?:^|\.)language_model\.model\.layers\.(\d+)\.self_attn\.attn$")


@triton.jit
def _record(Rounds, Full, Lengths, Widths, SeqLens, Starts,
            LR: tl.constexpr, BATCH: tl.constexpr, BLOCK: tl.constexpr,
            MAX_HISTORY: tl.constexpr, VERIFY: tl.constexpr):
    row = tl.arange(0, BLOCK)
    live = row < BATCH
    first = tl.load(Starts + row, live, 0)
    last = tl.load(Starts + row + 1, live, 0)
    width = last - first
    length = tl.load(SeqLens + row, live, 0)
    valid = (width == VERIFY) & (first == row * VERIFY) & (length >= VERIFY) & (length <= MAX_HISTORY)
    full = tl.min(tl.where(live, valid, True).to(tl.int32), axis=0)
    tl.atomic_add(Rounds + LR, 1)
    tl.atomic_add(Full + LR, full)
    tl.store(Lengths + LR * BATCH + row, length, live)
    tl.store(Widths + LR * BATCH + row, width, live)


def install(batch):
    """Install the hook for one fixed batch and return a GPU receipt reader."""
    import vllm
    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl, FlashAttentionMetadata
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from grouped_target import target_attention

    if vllm.__version__ != "0.30.0" or envs.VLLM_USE_V2_MODEL_RUNNER is not False:
        raise RuntimeError("GDN target split-KV requires vLLM 0.30.0 V1")
    if batch < 1:
        raise ValueError("Target split-KV requires a positive fixed batch size")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Target split-KV requires one visible CUDA device")

    split_rows = {layer: i for i, layer in enumerate(LAYERS)}
    counters = torch.zeros(len(LAYERS), dtype=torch.int32, device="cuda")
    full_batches = torch.zeros_like(counters)
    histories = torch.zeros((len(LAYERS), batch), dtype=torch.int32, device="cuda")
    widths = torch.zeros_like(histories)
    captured = {}
    prefill_graph_exclusions = 0
    native = FlashAttentionImpl.forward
    dispatch = GPUModelRunner._determine_batch_execution_and_padding

    @wraps(dispatch)
    def dispatch_verify(self, num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens,
                        use_cascade_attn, allow_microbatching=True, force_eager=False,
                        force_uniform_decode=None, force_has_lora=None, force_num_active_loras=None,
                        num_encoder_reqs=0):
        nonlocal prefill_graph_exclusions
        # Native V1 identifies uniform decode by token shape alone. A final
        # four-token prefill chunk can otherwise replay the captured verify
        # graph. Keep such real prefill batches on the original FA2 forward.
        if (force_uniform_decode is None and not force_eager and self.uniform_decode_query_len == WIDTH
                and max_num_scheduled_tokens == WIDTH and num_tokens == num_reqs * WIDTH
                and 0 < num_reqs <= batch):
            inputs = self.input_batch
            if (inputs.num_computed_tokens_cpu[:num_reqs] < inputs.num_prompt_tokens[:num_reqs]).any():
                force_eager = True
                prefill_graph_exclusions += 1
        return dispatch(self, num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens,
                        use_cascade_attn, allow_microbatching, force_eager, force_uniform_decode,
                        force_has_lora, force_num_active_loras, num_encoder_reqs)

    @wraps(native)
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        match = TARGET_NAME.search(layer.layer_name)
        layer_index = int(match[1]) if match is not None else None
        if (layer_index not in split_rows or attn_metadata is None
                or attn_metadata.max_query_len != WIDTH or not is_forward_context_available()):
            return native(self, layer, query, key, value, kv_cache, attn_metadata,
                          output, output_scale, output_block_scale)
        context = get_forward_context()
        descriptor = context.batch_descriptor
        if (context.cudagraph_runtime_mode != CUDAGraphMode.FULL or descriptor is None
                or not descriptor.uniform or descriptor.num_reqs != batch
                or descriptor.num_tokens != batch * WIDTH):
            return native(self, layer, query, key, value, kv_cache, attn_metadata,
                          output, output_scale, output_block_scale)

        if (self.vllm_flash_attn_version != 2 or get_tensor_model_parallel_world_size() != 1
                or self.dcp_world_size != 1 or self.pcp_world_size != 1
                or self.alibi_slopes is not None or self.sinks is not None
                or self.sliding_window != (-1, -1) or self.logits_soft_cap
                or self.kv_sharing_target_layer_name is not None
                or layer.attn_backend.forward_includes_kv_cache_update
                or output_scale is not None or output_block_scale is not None):
            raise RuntimeError("Unsupported FA2 setup for four-position GDN target split-KV")
        if (not isinstance(attn_metadata, FlashAttentionMetadata) or attn_metadata.causal is not True
                or attn_metadata.use_cascade or attn_metadata.mm_prefix_query_range_tensor is not None
                or attn_metadata.rswa_prefix_lens is not None):
            raise RuntimeError("GDN target split-KV requires native causal global attention metadata")

        count = attn_metadata.num_actual_tokens
        if (count != batch * WIDTH or query.shape != (count, 16, 256) or output.shape != query.shape
                or query.dtype != torch.bfloat16 or output.dtype != query.dtype or kv_cache.dtype != query.dtype
                or kv_cache.ndim != 4 or kv_cache.shape[1] != 4 or kv_cache.shape[-1] != 512):
            raise RuntimeError("GDN target split-KV capture does not have its required BF16 packed shape")
        starts, lengths, table = attn_metadata.query_start_loc, attn_metadata.seq_lens, attn_metadata.block_table
        if starts.shape != (batch + 1,) or lengths.shape != (batch,) or table.shape[0] != batch:
            raise RuntimeError("GDN target split-KV received a different packed metadata batch")
        keys, values = kv_cache.transpose(1, 2).split(256, dim=-1)
        target_attention(query, keys, values, starts, lengths, table, self.scale, out=output)
        _record[(1,)](counters, full_batches, histories, widths, lengths, starts, split_rows[layer_index],
                      batch, triton.next_power_of_2(batch), table.shape[1] * keys.shape[1], WIDTH)
        captured[layer_index] = (layer.layer_name, count, keys.shape[1])
        return output

    FlashAttentionImpl.forward = forward
    GPUModelRunner._determine_batch_execution_and_padding = dispatch_verify

    def receipt():
        rounds, full, last_lengths, last_widths = (t.tolist() for t in (counters, full_batches, histories, widths))
        result = {}
        for layer, (name, count, page) in sorted(captured.items()):
            row = split_rows[layer]
            end = last_lengths[row][0]
            result[name] = dict(layer_id=layer, rounds=rounds[row], full_batch_rounds=full[row],
                                last_sequence_lengths=last_lengths[row], last_query_widths=last_widths[row],
                                first_request_prefixes=list(range(end - WIDTH + 1, end + 1)),
                                capture_shapes=[[batch, count, 16, 256]], page_size=page)
        return dict(backend="TRITON_GDN_GROUPED_SPLIT_KV", original_backend="FLASH_ATTN_FA2",
                    splits=SPLITS, verification_width=WIDTH, batch=batch,
                    layer_ids=sorted(captured), layers=result,
                    prefill_graph_exclusions=prefill_graph_exclusions)

    return receipt
