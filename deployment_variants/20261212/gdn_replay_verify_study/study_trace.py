"""Read real history pointers and Replay cursors without changing the Graph."""

from functools import wraps
import json

from trace_rounds import REQUEST_PREFIX


def install(output, mode):
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    steps = []
    active = None
    capture = None
    run_batch = Scheduler.run_batch
    internal_state = Scheduler.get_internal_state

    def switch_capture(next_name):
        nonlocal capture
        if capture == next_name:
            return
        cudart = torch.cuda.cudart()
        if capture is not None:
            # Drain only at the two Nsight capture boundaries.
            torch.cuda.synchronize()
            cudart.cudaProfilerStop()
        capture = next_name
        if capture is not None:
            cudart.cudaProfilerStart()

    def run(self, batch, *args, **kwargs):
        nonlocal active
        reqs = batch.reqs
        formal = bool(reqs) and all(req.rid.startswith(REQUEST_PREFIX) for req in reqs)
        if not formal:
            return run_batch(self, batch, *args, **kwargs)
        segment = None
        if batch.forward_mode.is_decode():
            starts = [len(req.output_ids) for req in reqs]
            # The overlapping scheduler's host counts can lag a verify step.
            # The report filters on later, actual commit positions.
            if mode == "verify" and len(reqs) == 2:
                if max(starts) <= 1040:
                    segment = "early"
                elif min(starts) >= 7152 and max(starts) < 8192:
                    segment = "late"
            elif mode == "positions" and len(reqs) == 1:
                for point in (10240, 40960, 81920):
                    if point - 2176 <= starts[0] <= point + 128:
                        segment = str(point)
                        break
        if mode == "verify":
            switch_capture(segment)
        if segment is not None:
            active = dict(iteration=self.forward_ct + 1, ids=[req.rid for req in reqs],
                          segment=segment, events={})
        try:
            result = run_batch(self, batch, *args, **kwargs)
            if active is not None:
                assert batch.forward_iter == active["iteration"]
                steps.append(active)
            return result
        finally:
            active = None

    def snapshot(worker, batch, result):
        runner = worker.model_runner
        pool = runner.req_to_token_pool
        mamba = pool.mamba_pool
        graph = runner.decode_cuda_graph_runner
        attention = graph._replay_attn_backend()
        size = len(active["ids"])
        idx = pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices[:size])).long()
        # Replay refills the shared buffer. The Python ForwardMetadata view
        # still refers to the shape of the last capture (often batch 1).
        kv = attention.full_attn_backend.kv_indptr[:size + 1]
        columns = (batch.seq_lens[:size], kv[1:] - kv[:-1], idx, mamba.replayssm_write_pos[idx],
                   mamba.replayssm_cache_base[idx], mamba.replayssm_is_flush[idx])
        active["tensor"] = torch.stack(tuple(item.to(torch.int32) for item in columns), dim=1)
        active["graph_requests"] = int(graph.bs)
        active["real_requests"] = int(graph.raw_bs)
        active["query_rows"] = int(graph.raw_num_token)
        active["graph"] = bool(result.can_run_cuda_graph)

    def timed(stage, func, *args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = func(*args, **kwargs)
        end.record()
        active["events"][stage] = start, end
        return result

    forward = TpModelWorker.forward_batch_generation

    @wraps(forward)
    def verify_forward(self, *args, **kwargs):
        if active is None or not kwargs.get("is_verify"):
            return forward(self, *args, **kwargs)
        if mode == "verify":
            torch.cuda.nvtx.range_push(f"GDN_STUDY_VERIFY_{active['iteration']}")
            try:
                result = forward(self, *args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
        else:
            result = timed("verify_forward", forward, self, *args, **kwargs)
        snapshot(self, kwargs["forward_batch"], result)
        return result

    def instrument(name, stage):
        method = getattr(EagleDraftWorker, name)

        @wraps(method)
        def wrapped(*args, **kwargs):
            if active is None:
                return method(*args, **kwargs)
            return timed(stage, method, *args, **kwargs)

        setattr(EagleDraftWorker, name, wrapped)

    def get_internal_state(self, *args, **kwargs):
        if mode == "verify":
            switch_capture(None)
        state = internal_state(self, *args, **kwargs)
        if not steps:
            return state
        # Materialize positions and events only after generation has drained.
        width = len(steps[0]["ids"])
        assert all(len(step["ids"]) == width for step in steps)
        data = torch.stack([step["tensor"] for step in steps]).cpu().tolist()
        temp = output / "study-rounds.tmp"
        with temp.open("w") as stream:
            for step, values in zip(steps, data, strict=True):
                row = {key: value for key, value in step.items() if key not in ("tensor", "events")}
                row["positions"] = [dict(zip(("seq_lens", "history_kv", "mamba_slot", "write_pos",
                                              "cache_base", "flush_flag"), req, strict=True)) for req in values]
                row["gpu_ms"] = {key: begin.elapsed_time(end) for key, (begin, end) in step["events"].items()}
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        temp.replace(output / "study-rounds.jsonl")
        return state

    Scheduler.run_batch = run
    Scheduler.get_internal_state = get_internal_state
    TpModelWorker.forward_batch_generation = verify_forward
    if mode == "positions":
        instrument("draft", "draft")
        instrument("_draft_extend_for_decode", "draft_extend")
