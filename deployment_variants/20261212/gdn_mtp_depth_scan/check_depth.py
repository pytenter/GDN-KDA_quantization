"""Collect causal, acceptance and commit evidence outside formal timings."""

from collections import defaultdict
from functools import wraps
import json
from pathlib import Path

from trace_rounds import REQUEST_PREFIX


def install(k, ring, output, reference, scope):
    import torch
    from runner import write
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative import eagle_worker_common as common
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner as DraftGraph
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

    width = k + 1
    run, state = Scheduler.run_batch, Scheduler.get_internal_state
    forward, verify = TpModelWorker.forward_batch_generation, EAGLEWorkerV2.verify
    sample, commit = common.eagle_sample, common.commit_mamba_states_after_verify
    replay, execute = DraftGraph._replay_graph, DraftGraph.execute
    backend_init = TritonAttnBackend.__init__
    active = None
    probe = None
    targets = {}
    checked = defaultdict(list)
    native_rows = defaultdict(list)
    output_prefixes = {}
    first_logits = None
    graph_replays = defaultdict(int)
    events = []
    reference_logits = None
    reference_outputs = None

    def evidence_for(dataset):
        nonlocal reference_logits, reference_outputs
        if reference_logits is None:
            reference_logits = torch.load(reference / "native-logits.pt", map_location="cpu", weights_only=True)
            reference_outputs = json.loads((reference / "probes.json").read_text())
        return reference_outputs[dataset]["output_ids"], reference_logits[dataset]

    @wraps(backend_init)
    def init(self, model_runner, skip_prefill=False, kv_indptr_buf=None):
        backend_init(self, model_runner, skip_prefill, kv_indptr_buf)
        if not k or not hasattr(self, "replay_verify_seen"):
            return
        native = self.verify_shared_kv_fwd

        @wraps(native)
        def bind(*args, **kwargs):
            if self.replay_verify_layer == 3 and torch.cuda.is_current_stream_capturing():
                targets["args"] = args
            return native(*args, **kwargs)

        self.verify_shared_kv_fwd = bind

    @wraps(run)
    def observe(self, batch, *args, **kwargs):
        nonlocal active
        active = None
        if batch.forward_mode.is_decode() and len(batch.reqs) == 1:
            req = batch.reqs[0]
            if req.rid.startswith(REQUEST_PREFIX):
                mode, dataset, *_ = req.rid.removeprefix(REQUEST_PREFIX).split("-")
                active = dict(rid=req.rid, mode=mode, dataset=dataset, iteration=self.forward_ct + 1, gpu={})
        try:
            result = run(self, batch, *args, **kwargs)
            if active is not None:
                assert batch.forward_iter == active["iteration"]
                if k:
                    assert active["draft_graph"] and int(result.speculative_num_draft_tokens) == width
                if active["mode"] == "diag":
                    assert set(active["gpu"]) == ({"propose", "verify", "draft_extend"} if k else {"ordinary"})
                    events.append(active)
            return result
        finally:
            active = None

    def top_rows(scores):
        best = scores.topk(2, dim=-1)
        vals = best.values.tolist()
        ids = best.indices.tolist()
        tops = scores.argmax(-1).tolist()
        return [dict(top1=t, rank_ids=i, rank_logits=v, margin=v[0] - v[1])
                for t, i, v in zip(tops, ids, vals, strict=True)]

    @wraps(forward)
    def target(self, *args, **kwargs):
        nonlocal first_logits
        if not k and active is not None and active["mode"] == "diag":
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            result = forward(self, *args, **kwargs)
            b.record()
            active["gpu"]["ordinary"] = a, b
            return result
        result = forward(self, *args, **kwargs)
        if active is None:
            return result
        if active["mode"] == "native":
            scores = result.logits_output.next_token_logits
            assert scores is not None and scores.shape[0] == 1 and result.can_run_cuda_graph
            native_rows[active["dataset"]].append(scores[0].detach().cpu())
        if probe is None or not kwargs.get("is_verify"):
            return result
        graph = self.model_runner.decode_cuda_graph_runner
        batch = kwargs["forward_batch"]
        assert result.can_run_cuda_graph and graph.bs == graph.raw_bs == 1 and graph.raw_num_token == width
        q, _, _, _, _, _, qo, kv, idx, mask, causal, mp, span, *_ = targets["args"]
        assert q.shape == (width, 16, 256) and qo.tolist() == [0, width] and causal and span == width
        prefix = int(kv[1])
        assert prefix == probe["position"]
        slot = int(batch.req_pool_indices[0])
        table = self.model_runner.req_to_token_pool.req_to_token[slot]
        assert torch.equal(table[:prefix], idx[:prefix])
        assert torch.equal(table[prefix:prefix + width], batch.out_cache_loc)
        if mask is not None:
            begin, end = mp.tolist()
            live = mask[begin:end].view(width, prefix + width).bool()
            assert live[:, :prefix].all() and torch.equal(live[:, prefix:], torch.ones_like(live[:, prefix:]).tril())
        slots = torch.cat((idx[:prefix].long(), batch.out_cache_loc.long()))
        assert slots.unique().numel() == prefix + width
        probe.update(target_shape=[1, width, 0], full_history=prefix, causal_mask="linear tree")
        logits = result.logits_output.next_token_logits.detach().cpu()
        assert torch.isfinite(logits).all()
        probe["target_logits"] = top_rows(logits)
        if active["mode"] == "fixed" and probe["round"] == 0:
            first_logits = logits
        ref_ids, ref_scores = evidence_for(active["dataset"])
        history = output_prefixes[active["rid"]]
        errors = []
        if ref_ids[:len(history)] == history:
            for i, score in enumerate(logits):
                n = len(history) + i
                if n > len(ref_scores) or probe["candidates"][1:i + 1] != ref_ids[len(history):n]:
                    break
                baseline = ref_scores[n - 1].float()
                diff = score.float() - baseline
                current = probe["target_logits"][i]
                reference_top = top_rows(baseline[None, :])[0]
                errors.append(dict(
                    output_position=n + 1, relative_l2=float(diff.norm() / baseline.norm().clamp_min(1e-12)),
                    max_abs=float(diff.abs().max()), target=current, native=reference_top,
                    native_top1_under_target=float(score[reference_top["top1"]]),
                    target_top1_under_native=float(baseline[current["top1"]]),
                ))
        probe["shared_logits"] = errors
        probe["target_logical_suffix"] = batch.out_cache_loc.tolist()
        return result

    @wraps(sample)
    def accept(verify_input, batch, logits, grammar_mask=None):
        result = sample(verify_input, batch, logits, grammar_mask)
        if probe is not None:
            ids, lens, index = result
            n = int(lens[0])
            valid = index[0].tolist()
            assert 1 <= n <= width and valid == list(range(n)) + [-1] * (width - n)
            sent = ids[valid[:n]].tolist()
            assert sent == [row["top1"] for row in probe["target_logits"][:n]]
            assert sent[:-1] == probe["candidates"][1:n]
            assert n == width or sent[-1] != probe["candidates"][n]
            probe.update(accept_length=n, sent=sent, accepted_drafts=n - 1)
        return result

    @wraps(commit)
    def state_commit(*args, **kwargs):
        result = commit(*args, **kwargs)
        if probe is not None:
            assert "accept_length" in probe and "native_commit" not in probe
            probe["native_commit"] = True
        return result

    def ring_state(pool, slot):
        return tuple(int(getattr(pool, f"replayssm_{name}")[slot])
                     for name in ("write_pos", "cache_base", "is_flush"))

    @wraps(verify)
    def verify_round(self, batch, *args, **kwargs):
        nonlocal probe
        if active is None or active["mode"] not in {"fixed", "natural"}:
            return verify(self, batch, *args, **kwargs)
        req, = batch.reqs
        actual = batch.spec_info.draft_token.view(width)
        native = actual.tolist()
        rows = checked[req.rid]
        history = output_prefixes.setdefault(req.rid, [native[0]])
        if len(history) >= req.sampling_params.max_new_tokens:
            return verify(self, batch, *args, **kwargs)
        positions = batch.spec_info.positions.tolist()
        prefix = positions[0]
        assert positions == list(range(prefix, prefix + width))
        assert prefix == int(batch.seq_lens[0]) == len(req.origin_input_ids) + len(history) - 1
        assert native[0] == history[-1]
        forced = None
        if active["mode"] == "fixed":
            ref, _ = evidence_for(active["dataset"])
            if len(history) + k <= len(ref):
                actual[1:].copy_(actual.new_tensor(ref[len(history):len(history) + k]))
                # First- and middle-rejection probes retain all earlier correct IDs.
                forced = {1: 1, 3: min(k, 3)}.get(len(rows))
                if forced is not None:
                    actual[forced] = (int(actual[forced]) + 1000) % self.target_worker.model_config.vocab_size
        pool = self.target_worker.model_runner.req_to_token_pool
        slot = int(pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices))[0])
        wp, base, flush = ring_state(pool.mamba_pool, slot)
        assert flush or wp + width <= ring
        probe = dict(round=len(rows), position=prefix, output_before=len(history), native=native,
                     candidates=actual.tolist(), forced_column=forced, ring_before=[wp, base, flush])
        try:
            result = verify(self, batch, *args, **kwargs)
            n = probe["accept_length"]
            assert probe["native_commit"] and int(result.new_seq_lens[0]) == prefix + n
            new_wp = n if flush else wp + n
            new_base = (base + wp) % ring if flush else base
            expected = new_wp, new_base, int(new_wp + 2 * width > ring)
            assert ring_state(pool.mamba_pool, slot) == expected
            probe["ring_after"] = list(expected)
            rows.append(probe)
            active["probe"] = probe
            history.extend(probe["sent"])
            return result
        finally:
            probe = None

    @wraps(replay)
    def draft_replay(self, key, batch):
        assert key.size == 1 and key.variant_label == "grouped"
        if active is not None:
            active["draft_graph"] = True
            graph_replays[active["rid"]] += 1
        return replay(self, key, batch)

    @wraps(execute)
    def draft_execute(self, batch):
        result = execute(self, batch)
        row = active.get("probe") if active is not None else None
        if row is not None:
            qo, kv, indices = scope["captured_indices"]["grouped"]
            p = int(kv[1])
            assert qo.tolist() == [0, width] and p == int(batch.seq_lens[0]) - width == row["position"]
            assert batch.positions.tolist() == list(range(p, p + width))
            assert batch.out_cache_loc.tolist() == row["target_logical_suffix"]
            backend = self.draft_extend_attn_backend
            backend = getattr(backend, "full_attn_backend", backend)
            assert not backend.kv_index_translator.is_translating
            slot = int(batch.req_pool_indices[0])
            assert torch.equal(indices[:p], backend.req_to_token[slot, :p])
            row["draft_shape"] = [self.raw_bs, result.next_token_logits.shape[0], self.bs - self.raw_bs]
            assert row["draft_shape"] == [1, width, 0]
        return result

    def instrument(owner, name, key):
        native = getattr(owner, name)

        @wraps(native)
        def timed(*args, **kwargs):
            if active is None or active["mode"] != "diag":
                return native(*args, **kwargs)
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            result = native(*args, **kwargs)
            b.record()
            active["gpu"][key] = a, b
            return result

        setattr(owner, name, timed)

    @wraps(state)
    def export(self, *args, **kwargs):
        result = state(self, *args, **kwargs)
        if k and checked:
            write(output / "checks.json", checked)
            torch.save(first_logits, output / "first-shared-logits.pt")
        if not k and native_rows:
            torch.save({d: torch.stack(x) for d, x in native_rows.items()}, output / "native-logits.pt")
        write(output / "draft-replays.json", dict(
            paths=dict(graph_replays), shape=width, split_count=32 if k else None, target_capture=bool(targets),
        ))
        if events:
            torch.cuda.synchronize()
            write(output / "diagnostic.json", [
                dict(rid=x["rid"], iteration=x["iteration"],
                     gpu_ms={name: a.elapsed_time(b) for name, (a, b) in x["gpu"].items()}) for x in events
            ])
        return result

    TritonAttnBackend.__init__ = init
    Scheduler.run_batch = observe
    Scheduler.get_internal_state = export
    TpModelWorker.forward_batch_generation = target
    if k:
        common.eagle_sample = accept
        common.commit_mamba_states_after_verify = state_commit
        EAGLEWorkerV2.verify = verify_round
        DraftGraph._replay_graph = draft_replay
        DraftGraph.execute = draft_execute
        instrument(EagleDraftWorker, "draft", "propose")
        instrument(EAGLEWorkerV2, "verify", "verify")
        instrument(EagleDraftWorker, "_draft_extend_for_decode", "draft_extend")
