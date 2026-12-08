"""Keep prefill dense and restrict only the native MTP decode and append reads."""
from copy import copy
from hashlib import sha256
import json
import os
import weakref
from pathlib import Path

import torch
import triton
import triton.language as tl

from budget import BUDGET, DYNAMIC, POLICY, RECENT, REMOTE
from counters import Counter
from direct_kv import attend, extend_native
from ranking import select_blocks
from sparse import _observe_queries
from target_guide import TargetGuide

FOLDER = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
TRACE = os.environ["SPEED_PHASE"] != "formal"
OBS = 64
_last_batch = None
_last_span = None


def unit():
    pointer = FOLDER / "current-unit"
    return Path(pointer.read_text().strip()) if pointer.is_file() else None


def span(batch):
    global _last_batch, _last_span
    if _last_batch is not None and _last_batch() is batch:
        return _last_span
    prefix, count = batch.extend_prefix_lens_cpu[0], batch.extend_seq_lens_cpu[0]
    selected = unit()
    total = int((selected / "prompt-length.txt").read_text()) if selected else prefix + count
    assert prefix + count <= total
    _last_batch, _last_span = weakref.ref(batch), (prefix, count, total)
    return _last_span


def save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, sort_keys=True) + "\n")
    pending.replace(path)


def write_loc(backend, batch):
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc

    metadata = backend.forward_metadata
    value = metadata.out_cache_loc_full_physical
    if value is None:
        value = batch.out_cache_loc
    if not isinstance(value, torch.Tensor):
        value = unwrap_write_loc(value)[0]
    return value.reshape(-1)


@triton.jit
def _shorten(Full, Short, SUFFIX: tl.constexpr, BUDGET: tl.constexpr):
    count = tl.load(Full + 1)
    tl.store(Short, 0)
    tl.store(Short + 1, tl.minimum(count, BUDGET + SUFFIX))


class Selection:
    def __init__(self):
        self.counter = Counter(FOLDER)
        self.guide = TargetGuide() if POLICY == "F" else None
        self.passed = {}
        self.active = None
        self.checked = set()

    def setup(self, backend, q, layer):
        self.cache = backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        assert self.cache.shape[1:] == (4, 256) and q.dtype == self.cache.dtype == torch.bfloat16
        assert (layer.tp_q_head_num, layer.qk_head_dim) == (16, 256)
        if not hasattr(self, "by_head"):
            opts = dict(device=q.device, dtype=torch.int32)
            self.initial_old = torch.arange(REMOTE, **opts)
            self.by_head = self.initial_old.expand(4, -1).clone()
            self.ring = torch.zeros((OBS, 16, 256), device=q.device, dtype=q.dtype)
            self.tags = torch.full((OBS,), -1, device=q.device, dtype=torch.int64)
            self.scale = float(layer.scaling)

    def reset(self):
        self.active = unit()
        self.counter.reset(self.active)
        self.checked.clear()
        self.graph_calls = {}
        self.sequence_parts = []
        self.next_refresh = None
        self.event_number = 0
        self.history_upper = 0
        self.did_refresh = False
        self.by_head.copy_(self.initial_old.expand_as(self.by_head))
        if DYNAMIC:
            self.tags.fill_(-1)

    def rank(self, n, locations, *, prefill):
        assert self.next_refresh is None if prefill else self.next_refresh is not None
        if TRACE:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        if self.guide is not None and not prefill:
            positions = self.guide.position
            best = self.guide.rank(n, self.cache)
            source = "target_final_full_attention"
        else:
            if not prefill:
                mapping, request = locations
                locations = mapping[request.long().reshape(1), torch.arange(n, device=request.device)]
            positions = torch.arange(n - OBS, n, device=self.cache.device)
            ring_indices = positions % OBS
            torch._assert_async((self.tags[ring_indices] == positions).all(), "Stale draft scoring queries")
            best = select_blocks(self.ring[ring_indices], self.cache, locations, n, positions, self.scale)
            source = "draft"
        self.by_head.copy_(best)
        if prefill:
            self.next_refresh = n + 128
        else:
            self.next_refresh += 128 * (1 + (n - self.next_refresh) // 128)
            self.did_refresh = True
        self.counter.event(prefill, n, 0, 0)
        self.event_number += 1
        if TRACE and self.active:
            end.record()
            end.synchronize()
            chosen = best.tolist()
            old_end = n - RECENT
            if BUDGET == 1024:
                old_end -= old_end % 128
            assert all(len(row) == len(set(row)) == REMOTE and 0 <= min(row) <= max(row) < old_end
                       for row in chosen)
            if BUDGET == 1024:
                assert all(len({x // 128 for x in row}) == 4 for row in chosen)
            result = dict(history=n, prefill=prefill, source=source, query_count=positions.numel(),
                          positions=positions.tolist(), heads=chosen, oldest_limit=old_end,
                          block_size=128, gpu_ms=begin.elapsed_time(end), next_due=self.next_refresh)
            if source.startswith("target"):
                result.update(self.guide.receipt())
            save(self.active / f"refresh-{self.event_number:02d}.json", result)

    def prefill(self, backend, original, args, kwargs):
        q, _, _, layer, batch = args[:5]
        prefix, count, total = span(batch)
        assert q.shape[0] == count and batch.batch_size == 1
        if prefix == 0:
            self.reset()
        self.history_upper = total
        out = original(backend, *args, **kwargs)
        if DYNAMIC:
            n = min(OBS, count)
            absolute = torch.arange(prefix + count - n, prefix + count, device=q.device)
            self.ring.index_copy_(0, absolute % OBS, q.reshape(count, 16, 256)[-n:])
            self.tags.index_copy_(0, absolute % OBS, absolute)
            self.sequence_parts.append(write_loc(backend, batch).clone())
            if prefix + count == total and total > BUDGET:
                locations = torch.cat(self.sequence_parts)
                assert locations.numel() == total
                self.rank(total, locations, prefill=True)
        if prefix + count == total:
            self.sequence_parts.clear()
        if TRACE and self.active:
            with (self.active / "prefill-chunks.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(prefix=prefix, count=count, prompt=total, dense=True)) + "\n")
        return out

    def refresh(self, worker, batch):
        if not DYNAMIC or self.next_refresh is None:
            return
        # A round can commit at most four tokens. The upper bound avoids a
        # device-to-host scalar read on rounds which cannot reach the trigger.
        self.history_upper += 4
        if batch.seq_lens_cpu is not None:
            self.history_upper = int(batch.seq_lens_cpu[0])
        if self.history_upper < self.next_refresh:
            return
        history = (int(batch.seq_lens[0].item()) if batch.seq_lens_cpu is None
                   else self.history_upper)
        assert history <= self.history_upper
        self.history_upper = history
        if history >= self.next_refresh:
            self.rank(history, (worker.req_to_token_pool.req_to_token, batch.req_pool_indices[:1]),
                      prefill=False)

    def attention(self, backend, original, args, kwargs, path, suffix):
        q, _, _, layer, batch = args[:5]
        m = backend.forward_metadata
        assert m.custom_mask is None
        ptr, full = m.kv_indptr, m.kv_indices
        clone = copy(m)
        if suffix:
            if not hasattr(backend, "_budget_short"):
                backend._budget_short = ptr.new_zeros(2)
            clone.kv_indptr = backend._budget_short
            _shorten[(1,)](ptr, clone.kv_indptr, suffix, BUDGET)
            clone.num_kv_splits = torch.empty_like(m.num_kv_splits)
            backend.get_num_kv_splits(clone.num_kv_splits, clone.kv_indptr[1:2])
            output = attend(self, original, backend, args, kwargs, q, layer, batch, path, ptr, full, suffix, clone)
            slots, _ = backend._direct_gqa_indices[path]
        else:
            if DYNAMIC:
                inputs = q.reshape(q.shape[0], -1)
                _observe_queries[(inputs.shape[0], triton.cdiv(inputs.shape[1], 256))](
                    inputs, self.ring, self.tags, ptr, batch.spec_info.num_accept_tokens, inputs.shape[1], 256)
            output = extend_native(self, original, backend, args, kwargs, layer, ptr, full, clone)
            slots, _ = backend._direct_native_extend
        if TRACE:
            self.passed[path] = (ptr, full, clone.kv_indptr, slots, suffix, q.shape[0])
        return output

    def witness_graph(self, runner, path):
        if not TRACE:
            return
        assert runner is not None, path
        if getattr(runner, "_budget_audit", False):
            return
        execute = runner.execute

        def execution(*args, **kwargs):
            value = execute(*args, **kwargs)
            self.graph_calls[path] = self.graph_calls.get(path, 0) + 1
            return value

        runner.execute = execution
        runner._budget_audit = True

    def audit(self, paths):
        if not TRACE or not self.active:
            return
        for path in paths:
            label = f"after-refresh-{path}" if self.did_refresh else path
            if path not in self.passed or label in self.checked:
                continue
            ptr, full, short, slots, suffix, query_rows = self.passed[path]
            total = int(ptr[1].item())
            history = total - suffix
            if history <= BUDGET:
                continue
            kept = min(history, BUDGET)
            assert int(short[1].item()) == kept + suffix
            source = full.as_strided((total,), (1,), full.storage_offset())
            recent = torch.arange(history - (RECENT if DYNAMIC else BUDGET), total,
                                  device=slots.device).expand(4, -1)
            positions = torch.cat((self.by_head.long(), recent), dim=1) if DYNAMIC else recent
            assert positions.shape == (4, kept + suffix)
            assert all(row.unique().numel() == kept + suffix for row in positions)
            assert torch.equal(source[positions], slots[:, :kept + suffix])
            logical = positions.tolist()
            replay = self.graph_calls.get("decode" if suffix else "extend", 0)
            assert replay > 0
            save(self.active / f"read-{label}.json", dict(history=history, count=kept, heads=4, private=suffix,
                 verified_graph_replays=replay,
                 append_query_rows=query_rows if path == "extend" else 0, actual_slots_match=True,
                 logical_positions=logical, slots_sha256=sha256(slots[:, :kept + suffix].cpu().numpy().tobytes()).hexdigest()))
            self.checked.add(label)


def install():
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as Backend
    from sglang.srt.layers.attention.triton_backend import TritonMultiStepDraftBackend as Multi
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker as Worker
    import spec_adapter

    selection = Selection()
    constructor = Multi.__init__

    def init(self, *args, **kwargs):
        constructor(self, *args, **kwargs)
        for offset, backend in enumerate(self.attn_backends, 1):
            backend._budget_suffix = offset

    Multi.__init__ = init
    for method in ("forward_decode", "forward_extend"):
        native = getattr(Backend, method)

        def route(self, *args, _native=native, _method=method, **kwargs):
            q, _, _, layer, batch = args[:5]
            if not self.is_draft_runner:
                if (_method == "forward_extend" and batch.forward_mode.is_target_verify()
                        and int(layer.layer_id) == 31):
                    if selection.guide:
                        selection.guide.stage(self, q, layer, batch)
                    if TRACE:
                        m = self.forward_metadata
                        selection.target_full = (m.kv_indptr, m.kv_indices, batch.positions,
                                                 batch.req_pool_indices, self.req_to_token)
                return _native(self, *args, **kwargs)
            assert self.page_size == 1 and batch.batch_size == 1 and not self.enable_deterministic
            selection.setup(self, q, layer)
            if _method == "forward_decode":
                suffix = self._budget_suffix
                return selection.attention(self, _native, args, kwargs, f"decode{suffix}", suffix)
            if batch.forward_mode.is_draft_extend_v2():
                return selection.attention(self, _native, args, kwargs, "extend", 0)
            return selection.prefill(self, _native, args, kwargs)

        setattr(Backend, method, route)

    draft = Worker.draft
    def propose(self, batch):
        selection.witness_graph(self.cuda_graph_runner, "decode")
        selection.refresh(self, batch)
        result = draft(self, batch)
        selection.audit(("decode1", "decode2"))
        return result
    Worker.draft = propose

    append = Worker._draft_extend_for_decode
    def extend(self, *args, **kwargs):
        selection.witness_graph(self.cuda_graph_runner_for_draft_extend, "extend")
        result = append(self, *args, **kwargs)
        selection.audit(("extend",))
        return result
    Worker._draft_extend_for_decode = extend

    if selection.guide or TRACE:
        commit = HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
        def accepted(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track,
                     model, req_pool_indices=None):
            result = commit(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track,
                            model, req_pool_indices)
            if spec_adapter.MANAGER and self.linear_attn_backend.req_to_token_pool is spec_adapter.MANAGER.pool:
                if selection.guide:
                    selection.guide.commit(last_correct_step_indices)
                if TRACE and selection.active and "target" not in selection.checked:
                    ptr, full, positions, req, mapping = selection.target_full
                    n = int(ptr[1].item())
                    if n > BUDGET:
                        assert positions.tolist() == list(range(n, n + 4))
                        slots = full.as_strided((n,), (1,), full.storage_offset())
                        assert torch.equal(slots, mapping[req.reshape(-1)[0].long(), :n])
                        save(selection.active / "target-full-history.json",
                             dict(layer=31, full_prefix=n, target_positions=positions.tolist(),
                                  verified_actual_cache_mapping=True, absolute_positions=True))
                        selection.checked.add("target")
            return result
        HybridLinearAttnBackend.update_mamba_state_after_mtp_verify = accepted
