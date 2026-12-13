"""Separate short CUDA profiling ranges from the timed continuous decode rounds."""

from functools import wraps

from capture import POINTS
from trace_rounds import REQUEST_PREFIX


PROFILE_LEFT = 1152
PROFILE_RIGHT = 992
GUARD_ROUNDS = 6


def install(output):
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker
    from runner import write

    run = Scheduler.run_batch
    state = Scheduler.get_internal_state
    active = None
    region = None
    records = []
    switches = []

    def switch(next_region, iteration):
        nonlocal region
        if region == next_region:
            return
        cudart = torch.cuda.cudart()
        torch.cuda.synchronize()
        if region is not None:
            cudart.cudaProfilerStop()
        if next_region is not None:
            cudart.cudaProfilerStart()
        switches.append({"iteration": iteration, "before": region, "after": next_region})
        region = next_region

    @wraps(run)
    def observe(self, batch, *args, **kwargs):
        nonlocal active
        select = None
        if (batch.forward_mode.is_decode() and len(batch.reqs) == 1
                and batch.reqs[0].rid.startswith(REQUEST_PREFIX)):
            n = len(batch.reqs[0].output_ids)
            select = next((p for p in POINTS if p - PROFILE_LEFT <= n < p - PROFILE_RIGHT), None)
        iteration = self.forward_ct + 1
        switch(select, iteration)
        if select is not None:
            active = dict(iteration=iteration, point=select, events={})
        try:
            result = run(self, batch, *args, **kwargs)
            if active is not None:
                assert batch.forward_iter == iteration
                records.append(active)
            return result
        finally:
            active = None

    def timed(stage, fn, *args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        value = fn(*args, **kwargs)
        end.record()
        active["events"][stage] = start, end
        return value

    before_verify = TpModelWorker.forward_batch_generation

    @wraps(before_verify)
    def verify(self, *args, **kwargs):
        if active is None or not kwargs.get("is_verify", False):
            return before_verify(self, *args, **kwargs)
        torch.cuda.nvtx.range_push(f"GDN_STUDY_VERIFY_{active['iteration']}")
        try:
            result = timed("verify_forward", before_verify, self, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()
        graph = self.model_runner.decode_cuda_graph_runner
        batch = kwargs["forward_batch"]
        assert result.can_run_cuda_graph and graph.raw_bs == graph.bs == 1 and graph.raw_num_token == 4
        triton_attention = graph._replay_attn_backend().full_attn_backend
        physical = triton_attention.kv_indptr
        active["shape"] = [int(graph.raw_bs), int(graph.bs), int(graph.raw_num_token)]
        active["sequence"] = torch.stack((batch.seq_lens[0], physical[1] - physical[0]))
        return result

    def instrument(owner, method, name=None):
        native = getattr(owner, method)

        @wraps(native)
        def wrapped(*args, **kwargs):
            if active is None:
                return native(*args, **kwargs)
            return timed(name or method, native, *args, **kwargs)

        setattr(owner, method, wrapped)

    @wraps(state)
    def export(self, *args, **kwargs):
        if region is not None:
            switch(None, self.forward_ct + 1)
        result = state(self, *args, **kwargs)
        if records:
            torch.cuda.synchronize()
            frames = []
            for step in records:
                spans = step["events"]
                start = spans["draft"][0]
                seq, prefix = step["sequence"].tolist()
                assert seq == prefix
                frames.append(dict(
                    iteration=step["iteration"], point=step["point"], shape=step["shape"],
                    seq_lens=seq, history_kv=prefix,
                    gpu_intervals_ms={stage: [start.elapsed_time(a), start.elapsed_time(b)]
                                      for stage, (a, b) in spans.items()},
                    gpu_ms={stage: a.elapsed_time(b) for stage, (a, b) in spans.items()},
                ))
            write(output / "profile-intervals.json", dict(records=frames, switches=switches,
                                                          guard_rounds=GUARD_ROUNDS))
        return result

    Scheduler.run_batch = observe
    Scheduler.get_internal_state = export
    TpModelWorker.forward_batch_generation = verify
    instrument(EagleDraftWorker, "draft")
    instrument(EagleDraftWorker, "_draft_extend_for_decode", "draft_extend")
    instrument(EAGLEWorkerV2, "verify", "verify_total")
    instrument(eagle_worker_common, "eagle_sample", "accept")
    instrument(eagle_worker_common, "commit_mamba_states_after_verify", "state_commit")
