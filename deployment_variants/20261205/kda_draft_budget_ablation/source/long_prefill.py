"""Use the frozen C/D policies at the final query of a long, single-layer MLA prefill."""
from copy import copy
from hashlib import sha256
import os
from pathlib import Path


def install(trace):
    import torch
    import sparse
    from study import save_json
    from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor

    folder = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    pointer = folder / "current-unit"
    cached_unit = None
    cached_length = None

    def expected_prompt(current):
        nonlocal cached_unit, cached_length
        if not pointer.is_file():
            return current
        unit = Path(pointer.read_text().strip())
        if unit != cached_unit:
            cached_unit = unit
            cached_length = int((unit/"prompt-length.txt").read_text())
        return cached_length

    def span(fb):
        pre = fb.extend_prefix_lens_cpu[0]
        count = fb.extend_seq_lens_cpu[0]
        return pre, count, expected_prompt(pre+count)

    # Keep the target's FP32 prefill state across chunk boundaries. Native
    # handling of conv-state, MLA, and the final packed W16 write stays intact.
    import target
    from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
    target_forward = KDAAttnBackend.forward_extend
    active_span = None

    def track_prefill(backend, layer, forward_batch, *args, **kwargs):
        nonlocal active_span
        if forward_batch.forward_mode.is_target_verify():
            return target_forward(backend, layer, forward_batch, *args, **kwargs)
        current = span(forward_batch)
        pre, count, total = current
        assert pre+count<=total
        if trace and int(layer.layer_id)==0 and pointer.is_file():
            import json
            unit = Path(pointer.read_text().strip())
            with (unit/"target-prefill-chunks.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(start=pre,count=count,end=pre+count))+"\n")
        previous, active_span = active_span, current
        try:
            return target_forward(backend, layer, forward_batch, *args, **kwargs)
        finally:
            active_span = previous

    KDAAttnBackend.forward_extend = track_prefill

    class ChunkedLeap(target.LeapLayer):
        def prefill(self, fn, dispatcher, kw):
            assert active_span is not None
            pre, count, total = active_span
            if pre == 0 and count == total:
                return super().prefill(fn, dispatcher, kw)
            assert kw["cache_indices"].numel() == 1 and not kw.get("return_intermediate_states", False)
            if pre == 0:
                self.prefill_state = torch.zeros((1,self.heads,128,128),device="cuda",dtype=torch.float32)
                self.prefill_count = 0
            assert self.prefill_count == pre
            state = self.prefill_state
            output = fn(dispatcher, **dict(kw,v=kw["v"].contiguous(),ssm_states=state,
                                          cache_indices=torch.zeros_like(kw["cache_indices"])))
            self.prefill_count += count
            if self.prefill_count == total:
                self.codec.window.reset()
                self.codec.write(state[0])
                self.prefill_state = None
            return output

    target.LeapLayer = ChunkedLeap

    class LongPrefill(sparse.Selection):
        def __init__(self, arm, audit, profile, output):
            super().__init__(arm, trace, profile, output)
            self.long_prompt = False
            self.traced = set()

        def start(self):
            super().start()
            self.long_prompt = False
            self.traced.clear()

        def path_receipt(self, label, history, suffix, positions, actual, nquery):
            if not self.audit or not pointer.is_file():
                return
            unit = Path(pointer.read_text().strip())
            save_json(unit/f"read-{label}.json", dict(
                history=history, proposal_suffix=suffix, query_count=nquery,
                positions=positions.cpu().tolist(),
                positions_are_absolute=True, physical_addresses_verified=True,
                native_index_sha256=sha256(actual.cpu().contiguous().numpy().tobytes()).hexdigest(),
                refresh_history=self.refreshed, next_refresh=self.next_refresh,
                refresh_count=self.refresh_count, kv_heads=self.cache.shape[1]))

        def dispatch(self, fn, backend, args, kwargs, q, layer, fb, path):
            if path != "prefill":
                return super().dispatch(fn, backend, args, kwargs, q, layer, fb, path)
            pre, count, expected = span(fb)
            total = pre + count
            assert total <= expected and count == q.shape[0]
            if total <= sparse.BUDGET:
                return super().dispatch(fn, backend, args, kwargs, q, layer, fb, path)
            if total < expected:
                return fn(backend, *args, **kwargs)

            assert backend.is_draft_runner and backend.enable_deterministic and backend.page_size == 1
            assert fb.batch_size == 1 and args[0] is q and args[2] is layer and args[3] is fb
            m = backend.forward_metadata
            assert m.custom_mask is None
            assert layer.sliding_window_size is None or layer.sliding_window_size <= 0
            hist = total - 1
            self.long_prompt = True
            self.initial = total
            self.setup(q, layer)
            self.cache = backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
            assert self.cache.shape[1] == 1 and self.cache.shape[-1] == layer.qk_head_dim == 576
            assert self.cache.dtype == q.dtype == torch.bfloat16
            slots = m.out_cache_loc_full_physical
            if slots is None:
                slots = fb.out_cache_loc
            assert slots.numel() == count and fb.extend_seq_lens.numel() == 1
            if self.audit:
                assert int(m.kv_indptr[1]) == pre and int(fb.extend_seq_lens[0]) == count
            if pre:
                slots = torch.cat((m.kv_indices[:pre], slots))
            assert slots.numel() == total
            if self.arm == "D":
                queries = q[-sparse.OBSERVERS:].reshape(sparse.OBSERVERS, layer.tp_q_head_num, layer.qk_head_dim)
                self.refresh(slots, self.cache, hist, queries)
                absolute = torch.arange(total-sparse.OBSERVERS, total, device=q.device)
                self.ring.index_copy_(0, absolute % sparse.OBSERVERS, queries)
                self.tags.index_copy_(0, absolute % sparse.OBSERVERS, absolute)

            # All prompt K/V have already been written by the native Triton
            # prefill entry. MTP has one layer and exports only its LAST row.
            # No earlier attention output is consumed by the next draft step.
            ptr = m.kv_indptr.new_tensor([0, hist])
            short, chosen = self.select(backend, "ruler-prefill-last", ptr, slots[:-1], 0)
            reduced = copy(m)
            reduced.kv_indptr, reduced.kv_indices = short, chosen
            reduced.qo_indptr = m.qo_indptr.new_tensor([0, 1])
            reduced.max_extend_len = 1
            if m.out_cache_loc_full_physical is not None:
                reduced.out_cache_loc_full_physical = slots[-1:]
            one = copy(fb)
            one.out_cache_loc = fb.out_cache_loc[-1:]
            one.extend_seq_lens = fb.extend_seq_lens.new_tensor([1])
            one.extend_start_loc = fb.extend_seq_lens.new_tensor([0])
            one.extend_prefix_lens = fb.extend_seq_lens.new_tensor([sparse.BUDGET])
            output = args[1]
            output.zero_()
            backend.forward_metadata = reduced
            try:
                fn(backend, q[-1:], output[-1:], layer, one, *args[4:], **kwargs)
                if self.audit:
                    _, full, _, actual, logical, _ = self.passed["ruler-prefill-last"]
                    n = int(short[1])
                    assert n == sparse.BUDGET
                    indices = logical[:n].long()
                    assert torch.equal(full.index_select(0, indices).long(), actual[:n].long())
                    self.check_history(indices, hist)
                    # The unified kernel appends exactly this final-query KV.
                    self.path_receipt("ruler-prefill-last", hist, 1, indices, actual[:n], total)
            finally:
                backend.forward_metadata = m
            return output

        def check_history(self, ids, history):
            count = min(sparse.BUDGET, history)
            assert ids.numel() == count
            assert torch.all(ids[1:] > ids[:-1]).item()
            recent = min(count, sparse.RECENT) if self.arm == "D" and history > count else count
            assert torch.equal(ids[-recent:], torch.arange(history-recent, history, device=ids.device))
            if count > recent:
                assert (ids[:count-recent] < history-recent).all().item()

        def inspect(self, paths):
            if not self.audit or not self.long_prompt:
                return
            for path in paths:
                if path not in self.passed:
                    continue
                label = path + ("-after-refresh" if self.refresh_count > 1 else "")
                if label in self.traced:
                    continue
                ptr, full, short, chosen, logical, suffix = self.passed[path]
                total = int(ptr[1])
                n = int(short[1])
                history = total - suffix
                if history <= sparse.BUDGET:
                    continue
                assert n == sparse.BUDGET + suffix
                physical = full.as_strided((total,), (1,), full.storage_offset())
                ids = logical[:n].long()
                assert torch.equal(physical.index_select(0, ids).long(), chosen[:n].long())
                assert torch.all(ids[1:] > ids[:-1]).item()
                self.check_history(ids[:sparse.BUDGET], history)
                assert torch.equal(ids[sparse.BUDGET:], torch.arange(history,total,device=ids.device))
                self.path_receipt(label, history, suffix, ids[:sparse.BUDGET], chosen[:sparse.BUDGET], 1)
                self.traced.add(label)

    sparse.Selection = LongPrefill
    if not trace:
        return
    resolve = SchedulerBatchResultProcessor._resolve_spec_v2_tokens

    def observed(self, result, batch):
        unit = Path(pointer.read_text().strip()) if pointer.is_file() else None
        before = len(batch.reqs[0].output_ids) if unit and len(batch.reqs) == 1 else None
        output = resolve(self, result, batch)
        if before is not None and len(output) == 1 and output[0]:
            row = dict(output_offset=before, ids=output[0],
                       accepted_draft_tokens=result.num_correct_drafts_per_req_cpu[0])
            import json
            with (unit/"verification-rounds.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
        return output

    SchedulerBatchResultProcessor._resolve_spec_v2_tokens = observed
