"""Independent CUDA-event breakdown of Ling draft and selection on the deployed paths."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "pro6000_kda_f_optimized"))
from optimized_case import kda_case, measure, read, run as run_f


AUDIT_ROUNDS = (0, 31, 63)


class Events:
    def __init__(self, torch, with_rift):
        self.torch = torch
        self.rift = with_rift
        self.active = False
        self.stage = None
        self.rows = []
        self.captures = Counter()
        self.current = set()
        self.host = {}
        self.rank_calls = 0
        self.audit = {}
        self.sample_rows = None
        labels = [(name, stage) for name in ("draft_forward", "draft_attention", "native_pages",
                                             "rift_update", "rift_indices") for stage in range(3)]
        labels += [("target_graph", 0), ("rift_selection", 0)]
        labels += [("rift_rank", row) for row in range(64)]
        self.pairs = {}
        for label in labels:
            external = with_rift and label[0] in ("draft_attention", "rift_indices")
            pair = tuple(torch.cuda.Event(enable_timing=True, external=external) for _ in range(2))
            for event in pair:
                event.record()
            self.pairs[label] = pair
        torch.cuda.synchronize()

    @contextmanager
    def span(self, kind, stage, *, graph=False):
        key = kind, stage
        if graph and self.torch.cuda.is_current_stream_capturing():
            self.captures[key] += 1
        elif self.active:
            assert key not in self.current, key
            self.current.add(key)
        else:
            yield
            return
        a, b = self.pairs[key]
        a.record()
        start = time.perf_counter()
        try:
            yield
        finally:
            b.record()
            if self.active and not graph:
                self.host[key] = (time.perf_counter() - start) * 1000

    def audits_round(self):
        return self.active and len(self.rows) in AUDIT_ROUNDS

    def finish(self, start, outputs):
        torch = self.torch
        torch.cuda.synchronize()
        gpu = {}
        for kind in ("draft_forward", "draft_attention", "native_pages", "rift_update", "rift_indices"):
            gpu[kind] = [self.ms((kind, stage)) for stage in range(3)]
        for kind in ("target_graph", "rift_selection"):
            gpu[kind] = self.ms((kind, 0))
        ranks = [self.ms(("rift_rank", r)) for r in range(self.rank_calls)]
        assert all(v is not None and v >= 0 for v in ranks)
        assert all(v is not None and v >= 0 for k in ("draft_forward", "draft_attention") for v in gpu[k])
        assert gpu["target_graph"] is not None
        self.rows.append(dict(round=len(self.rows), wall_ms_including_sync=(time.perf_counter() - start) * 1000,
                              committed=sum(len(r.outputs[0].token_ids) for r in outputs if r.outputs),
                              gpu_ms=gpu, rank_ms=ranks, rank_calls=self.rank_calls,
                              rift_selection_host_ms=self.host.get(("rift_selection", 0)),
                              rift_update_host_ms=[self.host.get(("rift_update", i)) for i in range(3)],
                              history_read_audit=self.audit or None))
        self.current.clear()
        self.host.clear()
        self.audit = {}
        self.rank_calls = 0

    def ms(self, key):
        if key not in self.current:
            if not (self.rift and key[0] in ("draft_attention", "rift_indices")):
                return None
            assert self.captures[key] == 1, (key, self.captures)
        a, b = self.pairs[key]
        return a.elapsed_time(b)


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_USE_BREAKABLE_CUDAGRAPH="0", HF_HUB_OFFLINE="1")
    import torch
    from vllm.v1.attention.backends.mla import triton_mla
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    import fast_rift
    import kda_mla_graph
    import ranking

    rec = Events(torch, args.arm != "B")
    draft_type = SpecDecodeBaseProposer
    native_step, native_reset = LLMEngine.step, torch.cuda.reset_peak_memory_stats
    native_replay, native_attention = torch.cuda.CUDAGraph.replay, triton_mla.decode_attention_fwd
    native_load = draft_type.load_model
    native_metadata = draft_type.build_per_group_and_layer_attn_metadata
    native_first_pass = draft_type.set_inputs_first_pass
    native_pages = kda_mla_graph.causal_decode_rows
    forward = fast_rift.FastTargetGuided.forward
    execute = fast_rift.FastTargetGuided.execute
    sparse = fast_rift.FastTargetGuided.sparse
    update, indices = fast_rift.DraftBuffers.update, fast_rift.DraftBuffers.indices
    attention, start, rank = fast_rift.indexed_attention, fast_rift.FastTargetGuided.start, ranking.rank_remote

    def begin(*pos, **kw):
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_globals.get("__name__") == "measure" and "starts" in frame.f_locals:
                rec.active = True
                break
            frame = frame.f_back
        return native_reset(*pos, **kw)

    def step(engine):
        clock = time.perf_counter()
        output = native_step(engine)
        if rec.active:
            rec.finish(clock, output)
        return output

    def replay(graph, *pos, **kw):
        if not rec.active or rec.stage is not None:
            return native_replay(graph, *pos, **kw)
        with rec.span("target_graph", 0):
            return native_replay(graph, *pos, **kw)

    def metadata(self, common_attn_metadata, draft_index=0):
        rec.draft_index = draft_index
        return native_metadata(self, common_attn_metadata, draft_index=draft_index)

    def load(self, *pos, **kw):
        result = native_load(self, *pos, **kw)
        model = self.model
        native_call = type(model).__call__

        @wraps(native_call)
        def call(instance, *a, **b):
            if instance is not model or not rec.active:
                return native_call(instance, *a, **b)
            rec.stage = rec.draft_index
            try:
                with rec.span("draft_forward", rec.stage):
                    return native_call(instance, *a, **b)
            finally:
                rec.stage = None

        type(model).__call__ = call
        return result

    def b_attention(*pos, **kw):
        if rec.stage is None:
            return native_attention(*pos, **kw)
        with rec.span("draft_attention", rec.stage):
            result = native_attention(*pos, **kw)
        if rec.audits_round():
            lengths = pos[6]
            rec.audit[str(rec.stage)] = dict(packed=pos[0].shape[0], heads=pos[0].shape[1],
                                             native_visible_positions_min=int(lengths.min()),
                                             native_visible_positions_max=int(lengths.max()),
                                             native_visible_positions_sum=int(lengths.sum()))
        return result

    def b_pages(*pos, **kw):
        if rec.stage is None:
            return native_pages(*pos, **kw)
        with rec.span("native_pages", rec.stage):
            return native_pages(*pos, **kw)

    def f_first_pass(self, *pos, **kw):
        result = native_first_pass(self, *pos, **kw)
        if rec.audits_round():
            rec.sample_rows = result[1]
        return result

    def f_forward(state, fn, pos, kw):
        if state.stage is None:
            return forward(state, fn, pos, kw)
        rec.stage = state.stage[1]
        try:
            return forward(state, fn, pos, kw)
        finally:
            rec.stage = None

    def f_execute(state, fn, kw, stage, shape):
        with rec.span("draft_forward", stage):
            result = execute(state, fn, kw, stage, shape)
        if rec.audits_round():
            buffers, _ = state.active_buffers
            logical = buffers.logical[:, 0, :]
            positions = fast_rift.baseline._positions(kw["positions"])
            requests = buffers.requests[stage].long()
            indexed = logical.index_select(0, requests)
            counts = ((indexed >= 0) & (indexed <= positions[:, None]) &
                      (indexed < buffers.history[requests, None])).sum(-1)
            rows = rec.sample_rows.long() if stage == 0 else torch.arange(len(requests), device=requests.device)
            assert torch.equal(requests[rows], torch.arange(len(state.requests), device=rows.device))
            rec.audit[str(stage)] = dict(packed=positions.numel(), kv_heads=state.heads,
                                        committed_reads=int(counts.sum()),
                                        committed_reads_sampled_rows=int(counts[rows].sum()),
                                        per_query_histogram=dict(sorted(Counter(counts.tolist()).items())),
                                        sampled_local_row_histogram=dict(sorted(Counter((rows % (4 if stage == 0 else 1)).tolist()).items())))
        return result

    def f_sparse(state, *pos, **kw):
        prior_stage = rec.stage
        if state.active_buffers is not None:
            rec.stage = state.active_buffers[1]
        try:
            return sparse(state, *pos, **kw)
        finally:
            rec.stage = prior_stage

    def f_update(buffers, *pos, **kw):
        assert rec.stage is not None
        with rec.span("rift_update", rec.stage):
            return update(buffers, *pos, **kw)

    def f_indices(buffers, keys, stage):
        with rec.span("rift_indices", stage, graph=True):
            return indices(buffers, keys, stage)

    def f_attention(*pos, **kw):
        with rec.span("draft_attention", rec.stage, graph=True):
            return attention(*pos, **kw)

    def f_start(state, bound):
        with rec.span("rift_selection", 0):
            return start(state, bound)

    def f_rank(*pos, **kw):
        if not rec.active:
            return rank(*pos, **kw)
        slot = rec.rank_calls
        rec.rank_calls += 1
        with rec.span("rift_rank", slot):
            return rank(*pos, **kw)

    params = SimpleNamespace(base=args.base, out=args.out, length=args.length, batch=64,
                             repeat=args.repeat, strategy="B", precision="lq", check=False)
    with ExitStack() as stack:
        stack.enter_context(patch.object(LLMEngine, "step", step))
        stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats", begin))
        stack.enter_context(patch.object(torch.cuda.CUDAGraph, "replay", replay))
        if args.arm == "B":
            stack.enter_context(patch.object(draft_type, "load_model", load))
            stack.enter_context(patch.object(draft_type, "build_per_group_and_layer_attn_metadata", metadata))
            stack.enter_context(patch.object(triton_mla, "decode_attention_fwd", b_attention))
            stack.enter_context(patch.object(kda_mla_graph, "causal_decode_rows", b_pages))
            kda_case.run(params)
        else:
            stack.enter_context(patch.object(draft_type, "set_inputs_first_pass", f_first_pass))
            for cls, changes in ((fast_rift.FastTargetGuided, dict(forward=f_forward, execute=f_execute,
                                                                  sparse=f_sparse, start=f_start)),
                                 (fast_rift.DraftBuffers, dict(update=f_update, indices=f_indices))):
                for name, fn in changes.items():
                    stack.enter_context(patch.object(cls, name, fn))
            stack.enter_context(patch.object(fast_rift, "indexed_attention", f_attention))
            stack.enter_context(patch.object(ranking, "rank_remote", f_rank))
            run_f(params)

    timing = read(args.out / "timing.json")
    assert len(rec.rows) == measure.STEPS and [row["committed"] for row in rec.rows] == timing["per_round"]
    if args.arm == "F":
        assert sum(row["rank_calls"] for row in rec.rows) == read(args.out / "refresh_kernel.json")["timed_refreshes"]
    measure.save(args.out / "profile.json", dict(arm=args.arm, length=args.length, repeat=args.repeat,
                 batch=64, audit_rounds=AUDIT_ROUNDS, external_event_captures={str(k): v for k, v in rec.captures.items()},
                 includes_one_cuda_sync_per_round=True, wall_time_is_diagnostic_only=True, rounds=rec.rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, choices=(4096, 8192), required=True)
    parser.add_argument("--arm", choices=("B", "F"), required=True)
    parser.add_argument("--repeat", type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
