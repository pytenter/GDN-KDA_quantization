"""Graph-captured, fixed-batch vLLM MTP forward with paged RIFT reads.

vLLM still prepares each proposal, writes its normal BF16 cache, samples and
validates it. Only the three draft model forwards are captured here. Refresh
still runs outside the graphs with the original accepted-query policy.
"""

from collections import Counter
from functools import wraps

import torch
import triton
import triton.language as tl

import rift_vllm as baseline
from grouped_draft_attention import indexed_attention
from rift_indices import BUDGET, REMOTE
from rift_vllm import install_target_guided as install_baseline


SUFFIX = 4
WIDTH = BUDGET + SUFFIX
STAGES = 3
VERIFY_WIDTH = 4


@triton.jit
def _index_pages(PageTable, Committed, Old, Logical, Physical,
                 PAGE_COLS: tl.constexpr, PAGE_SIZE: tl.constexpr,
                 HEADS: tl.constexpr, BUDGET_K: tl.constexpr, OLD_K: tl.constexpr,
                 WIDTH_K: tl.constexpr, DRAFT_STEP: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    index = tl.program_id(2) * TILE + tl.arange(0, TILE)
    length = tl.load(Committed + row)
    count = tl.minimum(length, BUDGET_K)
    old = tl.load(Old + (row * HEADS + head) * OLD_K + index, index < OLD_K, 0)
    shortened = tl.where(index < OLD_K, old, length - BUDGET_K + index)
    pos = tl.where(length > BUDGET_K, shortened, index)
    pos = tl.where(index < count, pos, length + index - count)
    valid = (index < count + DRAFT_STEP) & (pos >= 0) & (pos // PAGE_SIZE < PAGE_COLS)
    page = tl.load(PageTable + row * PAGE_COLS + pos // PAGE_SIZE, valid, other=0)
    slot = page * PAGE_SIZE + pos % PAGE_SIZE
    out = (row * HEADS + head) * WIDTH_K + index
    tl.store(Logical + out, tl.where(valid, pos, -1), index < WIDTH_K)
    tl.store(Physical + out, tl.where(valid, slot, -1), index < WIDTH_K)


class DraftBuffers:
    def __init__(self, rows, heads, table, history):
        dev = table.device
        self.table = torch.empty(table.shape, device=dev, dtype=table.dtype)
        self.history = torch.empty_like(history, memory_format=torch.contiguous_format)
        self.remote = torch.empty((rows, heads, REMOTE), device=dev, dtype=torch.long)
        self.logical = torch.empty((rows, heads, WIDTH), device=dev, dtype=torch.int32)
        self.physical = torch.empty_like(self.logical)
        single = torch.arange(rows, device=dev, dtype=torch.int32)
        self.requests = (single.repeat_interleave(VERIFY_WIDTH), single, single)
        self.selection = None

    def update(self, metadata, lengths, remote, request_ids):
        self.table.copy_(metadata.block_table_tensor)
        self.history.copy_(lengths)
        selected = tuple(remote[request_id] for request_id in request_ids)
        if self.selection is None or any(a is not b for a, b in zip(self.selection, selected)):
            # Keep owning references for the identity check across requests and refreshes.
            torch.stack(selected, out=self.remote)
            self.selection = selected

    def indices(self, keys, step):
        rows, heads, _ = self.logical.shape
        _index_pages[(rows, heads, triton.cdiv(WIDTH, 128))](
            self.table, self.history, self.remote, self.logical, self.physical,
            self.table.shape[1], keys.shape[1], heads, BUDGET, REMOTE, WIDTH, step, 128,
        )
        return self.logical, self.physical, self.requests[step]


def _tensor_identity(tensor):
    return tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype


class FastTargetGuided(baseline.TargetGuided):
    def __init__(self, model):
        super().__init__(model)
        self.heads = 4 if model == "gdn" else 1
        self.buffers = {}
        self.graphs = {}
        self.warmed = set()
        self.active_buffers = None
        self.graph_replays = [0] * STAGES
        self.graph_loads = [0] * STAGES
        self.graph_enabled = False
        self.uniform_verify = False
        self.graph_pool = None
        self.dispatch = Counter()
        self.last_proposal = None

    def start(self, bound):
        super().start(bound)
        metadata = bound["common_attn_metadata"]
        self.uniform_verify = (
            bound["num_speculative_tokens"] == STAGES
            and not any(self.prefilling)
        )
        self.last_proposal = dict(tokens=metadata.num_actual_tokens, max_query=metadata.max_query_len,
                                  rows=len(self.requests), requested_draft=bound["num_speculative_tokens"],
                                  has_rejections=bound["num_rejected_tokens_gpu"] is not None,
                                  prefilling=sum(self.prefilling))

    def sparse(self, layer, query, keys, values, metadata):
        if self.active_buffers is None:
            return super().sparse(layer, query, keys, values, metadata)
        buffers, step = self.active_buffers
        assert self.is_draft(layer) and metadata.num_actual_tokens == query.shape[0]
        assert self.target is not None and keys.data_ptr() != self.target.kv_cache.data_ptr()
        assert keys.shape[2] == self.heads
        logical, physical, requests = buffers.indices(keys, step)
        positions = baseline._positions(self.proposer._get_positions(query.shape[0])).contiguous()
        if self.model == "kda":
            query = baseline._absorbed(query, layer)
        # Ling's MLA draft has near ties at BF16 probability rounding.
        # Preserve the old FP32-weighted value reduction with a BF16 residual.
        result, _ = indexed_attention(query, keys, values, logical, physical, positions,
                                      requests, layer.impl.scale, compensate=self.model == "kda")
        # The attention call is inside the graph. These device counters are
        # updated on replay and remain independent of the host replay counter.
        self.fast_read_counts[step].add_(1)
        self.fast_budget_counts[step].add_((buffers.history >= BUDGET).sum())
        return result

    def forward(self, native_forward, args, kwargs):
        if self.proposer is None or self.stage is None:
            self.dispatch["no_stage"] += 1
            return native_forward(*args, **kwargs)
        metadata, step = self.stage
        if not self.uniform_verify:
            self.dispatch["prefill_or_not_three_drafts"] += 1
            return native_forward(*args, **kwargs)
        if step not in range(STAGES) or not all(req in self.remote for req in self.requests):
            self.dispatch["no_full_selection"] += 1
            return native_forward(*args, **kwargs)
        rows = len(self.requests)
        packed = rows * (VERIFY_WIDTH if step == 0 else 1)
        if (args or kwargs["positions"].shape[-1] != packed or metadata.num_actual_tokens != packed
                or metadata.block_table_tensor.shape[0] != rows):
            self.dispatch["nonuniform_stage"] += 1
            self.uniform_verify = False
            return native_forward(*args, **kwargs)
        self.dispatch[f"fast_stage_{step}"] += 1
        shape = tuple(metadata.block_table_tensor.shape)
        if shape not in self.buffers:
            self.buffers[shape] = DraftBuffers(rows, self.heads, metadata.block_table_tensor,
                                               self.accepted_lengths)
            if not hasattr(self, "fast_read_counts"):
                self.fast_read_counts = torch.zeros(STAGES, device=self.accepted_lengths.device,
                                                    dtype=torch.int64)
                self.fast_budget_counts = torch.zeros_like(self.fast_read_counts)
        buffers = self.buffers[shape]
        buffers.update(metadata, self.accepted_lengths, self.remote, self.requests)
        if step:
            torch._assert_async((metadata.seq_lens == self.accepted_lengths + step).all(),
                                "draft stage advanced the wrong relative position")
        self.active_buffers = buffers, step
        try:
            return self.execute(native_forward, kwargs, step, shape)
        finally:
            self.active_buffers = None

    def execute(self, native_forward, kwargs, step, shape):
        if not self.graph_enabled or shape[0] != self.proposer.max_batch_size:
            return native_forward(**kwargs)
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        context = get_forward_context()
        assert context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        [layer] = self.proposer._draft_attn_layer_names
        slots = context.slot_mapping[layer]
        assert slots.numel() == kwargs["positions"].shape[-1]
        identity = {name: _tensor_identity(value) if value is not None else None
                    for name, value in kwargs.items()}
        identity["write_slots"] = _tensor_identity(slots)
        key = step, shape
        if key not in self.warmed:
            result = native_forward(**kwargs)
            self.warmed.add(key)
            return result
        if key not in self.graphs:
            if self.graph_pool is None:
                # Stage graphs replay in strict order and may share the private pool.
                # Their result tensors are held until the native proposer consumes them.
                self.graph_pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool):
                result = native_forward(**kwargs)
            self.graphs[key] = graph, result, identity
            self.graph_loads[step] += 1
        graph, result, expected = self.graphs[key]
        if identity != expected:
            raise RuntimeError(f"MTP stage {step} replaced a captured model input or its KV write map")
        graph.replay()
        self.graph_replays[step] += 1
        return result

    def receipt(self):
        result = super().receipt()
        actual = self.fast_read_counts.tolist() if hasattr(self, "fast_read_counts") else [0] * STAGES
        budget = self.fast_budget_counts.tolist() if hasattr(self, "fast_budget_counts") else [0] * STAGES
        result["decode_reads"] = [a+b for a,b in zip(result["decode_reads"], actual)]
        result["history_budget_reads"] = [a+b for a,b in zip(result["history_budget_reads"], budget)]
        result["draft_graph"] = dict(captures=self.graph_loads[:], replays=self.graph_replays[:],
                                     indexed_forwards=actual, read_layout="paged_per_head_2k",
                                     dispatch=dict(self.dispatch), last_proposal=self.last_proposal,
                                     enabled=self.graph_enabled, probability_residual=self.model == "kda")
        if any(actual):
            step = max(i for i, count in enumerate(actual) if count)
            rows = len(self.requests)
            result["last_read"] = dict(step=step, requests=rows, indexed_width=WIDTH,
                                       kv_heads=self.heads, grid_rows=rows * (VERIFY_WIDTH if step == 0 else 1))
        return result


def install_target_guided(model, budget=2048):
    """Install graph-based F before constructing a single pinned vLLM engine."""
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    old_cls = baseline.TargetGuided
    baseline.TargetGuided = FastTargetGuided
    try:
        receipt = install_baseline(model, budget)
    finally:
        baseline.TargetGuided = old_cls
    state = receipt.__self__
    original = SpecDecodeBaseProposer.load_model

    @wraps(original)
    def load(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.method != "mtp" or self.constant_draft_positions or self.parallel_drafting:
            raise RuntimeError("Graph RIFT requires the native sequential MTP proposer")
        state.graph_enabled = not (self.vllm_config.model_config.enforce_eager
                                   or self.speculative_config.enforce_eager)
        draft = self.model
        model_type = type(draft)
        # vLLM's compiled __call__ can dispatch directly to AOT without using
        # instance.forward. Wrap that original dispatch for this drafter only.
        native_call = model_type.__call__

        @wraps(native_call)
        def call(instance, *model_args, **model_kwargs):
            if instance is draft:
                return state.forward(native_call.__get__(instance), model_args, model_kwargs)
            return native_call(instance, *model_args, **model_kwargs)

        model_type.__call__ = call
        return result

    SpecDecodeBaseProposer.load_model = load
    return receipt
