"""Qualify active draft/target Graphs and collect separate short timing ranges."""

from functools import wraps
from pathlib import Path

from trace_rounds import REQUEST_PREFIX

PROFILE_LOW = 80
PROFILE_HIGH = 144


def install(output: Path, scope, shapes):
    import torch
    from detail import replay_state
    from runner import write
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative import eagle_worker_common as common
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner as ExtendGraph,
    )
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

    before_run = Scheduler.run_batch
    before_state = Scheduler.get_internal_state
    before_verify = EAGLEWorkerV2.verify
    before_forward = TpModelWorker.forward_batch_generation
    before_sample = common.eagle_sample
    before_commit = common.commit_mamba_states_after_verify
    before_execute = ExtendGraph.execute
    before_extend = EagleDraftWorker._draft_extend_for_decode
    before_replay = ExtendGraph._replay_graph
    current = None
    active = None
    qualification = {}
    token_history = {}
    graph_hits = {}
    event_rows = []

    @wraps(before_run)
    def run(self, batch, *args, **kwargs):
        nonlocal active
        reqs = batch.reqs
        old = scope["route"]
        active = None
        if len(reqs) == 1 and reqs[0].rid.startswith(REQUEST_PREFIX):
            req = reqs[0]
            phase, _, _, route = req.rid.removeprefix(REQUEST_PREFIX).split("-")
            scope["route"] = route
            if batch.forward_mode.is_decode():
                n = len(req.output_ids)
                active = dict(rid=req.rid, phase=phase, route=route, iteration=self.forward_ct + 1,
                              profile=phase == "timing" and PROFILE_LOW <= n < PROFILE_HIGH)
        try:
            return before_run(self, batch, *args, **kwargs)
        finally:
            active = None
            scope["route"] = old

    def state_info(pool, slot):
        return tuple(int(getattr(pool, f"replayssm_{name}")[slot])
                     for name in ("write_pos", "cache_base", "is_flush"))

    def logits_brief(logits):
        assert logits.ndim == 2 and logits.shape[0] == 4
        assert torch.isfinite(logits).all()
        top = logits.topk(2, dim=-1)
        return dict(top1=logits.argmax(-1).tolist(),
                    margin=(top.values[:, 0] - top.values[:, 1]).tolist())

    @wraps(before_forward)
    def forward(self, *args, **kwargs):
        res = before_forward(self, *args, **kwargs)
        if current is not None and kwargs.get("is_verify"):
            assert res.can_run_cuda_graph
            current["target_suffix_slots"] = kwargs["forward_batch"].out_cache_loc.tolist()
            logits = res.logits_output.next_token_logits
            current["target"] = logits_brief(logits)
            if current["snapshot"]:
                current["target_logits"] = logits.detach().cpu()
        return res

    @wraps(before_sample)
    def sample(verify_input, batch, logits_output, grammar_mask=None):
        result = before_sample(verify_input, batch, logits_output, grammar_mask)
        if current is not None:
            pred, lens, idx = result
            n = int(lens[0])
            rows = idx[0].tolist()
            assert rows[:n] == list(range(n)) and rows[n:] == [-1] * (4 - n)
            submitted = pred[rows[:n]].tolist()
            assert submitted == current["target"]["top1"][:n]
            assert submitted[:-1] == current["candidates"][1:n]
            assert n == 4 or submitted[-1] != current["candidates"][n]
            current.update(accept_length=n, accepted_drafts=n - 1, submitted=submitted)
        return result

    @wraps(before_commit)
    def commit(*args, **kwargs):
        res = before_commit(*args, **kwargs)
        if current is not None:
            assert "accept_length" in current and "commit_called" not in current
            current["commit_called"] = True
        return res

    @wraps(before_verify)
    def verify(self, batch, *args, **kwargs):
        nonlocal current
        if active is None or active["phase"] != "qual":
            return before_verify(self, batch, *args, **kwargs)
        req, = batch.reqs
        candidates = batch.spec_info.draft_token.view(4)
        native = candidates.tolist()
        rows = qualification.setdefault(req.rid, [])
        tokens = token_history.setdefault(req.rid, [native[0]])
        if len(tokens) >= req.sampling_params.max_new_tokens:
            return before_verify(self, batch, *args, **kwargs)
        step = len(rows)
        pos = batch.spec_info.positions.tolist()
        assert native[0] == tokens[-1] and pos == list(range(pos[0], pos[0] + 4))
        assert pos[0] == int(batch.seq_lens[0]) == len(req.origin_input_ids) + len(tokens) - 1
        forced = {1: 1, 3: 3}.get(step)
        if forced is not None:
            candidates[forced] = (native[forced] + 1000) % self.target_worker.model_config.vocab_size
        pool = self.target_worker.model_runner.req_to_token_pool
        slot = int(pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices))[0])
        old_wp, old_base, old_flush = state_info(pool.mamba_pool, slot)
        current = dict(round=step, position=pos[0], before=len(tokens), native=native,
                       candidates=candidates.tolist(), forced_column=forced,
                       ring_before=[old_wp, old_base, old_flush], snapshot=step < 5)
        try:
            res = before_verify(self, batch, *args, **kwargs)
            n = current["accept_length"]
            assert current["commit_called"] and int(res.new_seq_lens[0]) == pos[0] + n
            wp = n if old_flush else old_wp + n
            base = (old_base + old_wp) % 16 if old_flush else old_base
            expected = (wp, base, int(wp + 8 > 16))
            assert state_info(pool.mamba_pool, slot) == expected
            current["ring_after"] = list(expected)
            if current["snapshot"]:
                digest, = replay_state(pool.mamba_pool, [slot])
                digest.pop("physical_state_slot")
                current["valid_state_sha"] = digest
            rows.append(current)
            active["qual"] = current
            tokens.extend(current["submitted"])
            return res
        finally:
            current = None

    def interval(fn, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        res = fn(*args, **kwargs)
        stop.record()
        return res, (start, stop)

    @wraps(before_replay)
    def replay(self, key, batch):
        if active is None:
            return before_replay(self, key, batch)
        assert key.size == 1 and key.variant_label == active["route"]
        active["ran_extend_graph"] = True
        if not active["profile"]:
            return before_replay(self, key, batch)
        res, active["graph_events"] = interval(before_replay, self, key, batch)
        return res

    @wraps(before_execute)
    def execute(self, batch):
        res = before_execute(self, batch)
        frame = None if active is None else active.get("qual")
        if frame is None:
            return res
        assert self.bs == self.raw_bs == 1 and batch.input_ids.numel() == 4
        backend = self.draft_extend_attn_backend
        backend = getattr(backend, "full_attn_backend", backend)
        # The live backend can still hold an eager metadata object after a
        # replay. Inspect the tensors passed into the selected captured kernel.
        qo, kv, indices = scope["captured_indices"][active["route"]]
        p = int(kv[1])
        assert p == int(batch.seq_lens[0]) - 4 == frame["position"]
        assert qo.tolist() == [0, 4] and indices.numel() >= p
        assert batch.positions.tolist() == list(range(p, p + 4))
        slot = int(batch.req_pool_indices[0])
        translating = backend.kv_index_translator.is_translating
        expected = backend.kv_read_tables.full[0, :p] if translating else backend.req_to_token[slot, :p]
        history = indices[:p]
        if not torch.equal(history, expected):
            bad = (history != expected).nonzero().flatten()[:8]
            raise AssertionError(dict(prefix=p, slot=slot, translating=translating, mismatches=bad.tolist(),
                                      read=history[bad].tolist(), expected=expected[bad].tolist()))
        assert batch.out_cache_loc.tolist() == frame["target_suffix_slots"]
        assert torch.equal(self.buffers.out_cache_loc[:4], batch.out_cache_loc)
        physical_suffix = (backend.cuda_graph_out_cache_loc_full_physical[:4]
                           if translating else self.buffers.out_cache_loc[:4])
        actual_slots = torch.cat((history.long(), physical_suffix.long()))
        assert actual_slots.unique().numel() == p + 4
        frame["draft_kv"] = dict(history=p, first_query=p, suffix=4, page_size=1, exact_index_table=True,
                                 suffix_reuses_verify_slots=True, translating=translating)
        frame["draft"] = logits_brief(res.next_token_logits)
        if frame["snapshot"]:
            frame["draft_logits"] = res.next_token_logits.detach().cpu()
        return res

    @wraps(before_extend)
    def extend(self, *args, **kwargs):
        if active is None:
            return before_extend(self, *args, **kwargs)
        if active["profile"]:
            res, events = interval(before_extend, self, *args, **kwargs)
            event_rows.append((active["rid"], active["iteration"], events, active["graph_events"]))
        else:
            res = before_extend(self, *args, **kwargs)
        assert active["ran_extend_graph"]
        hits = graph_hits.setdefault(active["rid"], [])
        hits.append(active["iteration"])
        return res

    @wraps(before_state)
    def state(self, *args, **kwargs):
        res = before_state(self, *args, **kwargs)
        write(output / "draft-graphs.json", dict(
            capture_shapes=[dict(route=r, layer=l, rows=n, query_heads=hq, kv_heads=hkv, dim=d)
                            for r, l, n, hq, hkv, d in sorted(shapes)],
            replay_iterations=graph_hits,
        ))
        if qualification:
            temporary = output / "qualification.tmp"
            torch.save(qualification, temporary)
            temporary.replace(output / "qualification.pt")
        if event_rows:
            torch.cuda.synchronize()
            write(output / "draft-events.json", [
                dict(rid=rid, iteration=i, draft_extend_gpu_ms=a.elapsed_time(b),
                     extend_graph_gpu_ms=c.elapsed_time(d))
                for rid, i, (a, b), (c, d) in event_rows
            ])
        return res

    Scheduler.run_batch = run
    Scheduler.get_internal_state = state
    TpModelWorker.forward_batch_generation = forward
    common.eagle_sample = sample
    common.commit_mamba_states_after_verify = commit
    EAGLEWorkerV2.verify = verify
    ExtendGraph._replay_graph = replay
    ExtendGraph.execute = execute
    EagleDraftWorker._draft_extend_for_decode = extend
