"""Observe scheduler commits and optionally time the existing NEXTN stages."""

from functools import wraps
import json
from pathlib import Path
from time import perf_counter_ns


REQUEST_PREFIX = "replay-long-"


def install(output: Path, profile: bool):
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

    run_batch = Scheduler.run_batch
    process_batch_result = Scheduler.process_batch_result
    get_internal_state = Scheduler.get_internal_state
    frames = []
    active = None

    def counts(batch):
        return {req.rid: min(len(req.output_ids), req.sampling_params.max_new_tokens)
                for req in batch.reqs if req.rid.startswith(REQUEST_PREFIX)}

    def run(self, batch, *args, **kwargs):
        nonlocal active
        ids = [req.rid for req in batch.reqs if req.rid.startswith(REQUEST_PREFIX)]
        if not ids:
            return run_batch(self, batch, *args, **kwargs)
        assert len(ids) == len(batch.reqs), "measurement and unrelated requests mixed"
        active = {"mode": batch.forward_mode.name, "ids": ids, "graph": {}, "events": {},
                  "launch_ns": perf_counter_ns()}
        try:
            result = run_batch(self, batch, *args, **kwargs)
            result.long_decode_frame = active
            return result
        finally:
            active = None

    def process(self, batch, result):
        frame = getattr(result, "long_decode_frame", None)
        if frame is None:
            return process_batch_result(self, batch, result)
        frame["before"] = counts(batch)
        process_batch_result(self, batch, result)
        frame["done_ns"] = perf_counter_ns()
        frame["after"] = counts(batch)
        frame["forward_iter"] = batch.forward_iter
        frame["verify_graph"] = bool(result.can_run_cuda_graph)
        frame["verify_positions_per_request"] = result.speculative_num_draft_tokens
        frame["accepted_drafts"] = result.num_correct_drafts_per_req_cpu
        frames.append(frame)

    def internal_state(self, *args, **kwargs):
        state = get_internal_state(self, *args, **kwargs)
        if not frames:
            return state
        if profile:
            # Resolve the events once after the requests have finished.
            torch.cuda.synchronize()
        origin = next((pair[0] for frame in frames for pair in frame["events"].values()), None)
        temporary = output / "rounds.tmp"
        with temporary.open("w") as stream:
            for frame in frames:
                row = {key: val for key, val in frame.items() if key != "events"}
                row["gpu_intervals_ms"] = {
                    name: [origin.elapsed_time(start), origin.elapsed_time(end)]
                    for name, (start, end) in frame["events"].items()
                }
                row["gpu_elapsed_ms"] = {
                    name: start.elapsed_time(end) for name, (start, end) in frame["events"].items()
                }
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        temporary.replace(output / "rounds.jsonl")
        return state

    Scheduler.run_batch = run
    Scheduler.process_batch_result = process
    Scheduler.get_internal_state = internal_state

    def watch_graph(cls, stage):
        execute = cls.execute

        @wraps(execute)
        def call(self, forward_batch, *args, **kwargs):
            if active is None or active["mode"] != "DECODE":
                return execute(self, forward_batch, *args, **kwargs)
            input_ids = forward_batch.input_ids
            result = execute(self, forward_batch, *args, **kwargs)
            # The draft graph sometimes receives implicit inputs and fills
            # them during replay preparation. The batch size comes from the graph.
            active["graph"][stage] = {"real_requests": int(self.raw_bs),
                                      "graph_requests": int(self.bs),
                                      "input_rows": input_ids.numel() if input_ids is not None else None}
            return result

        cls.execute = call

    watch_graph(DecodeCudaGraphRunner, "verify")
    watch_graph(EAGLEDraftCudaGraphRunner, "draft")
    watch_graph(EAGLEDraftExtendCudaGraphRunner, "draft_extend")

    def measure(owner, method, stage, *, only_verify=False):
        original = getattr(owner, method)

        @wraps(original)
        def call(*args, **kwargs):
            if active is None or active["mode"] != "DECODE":
                return original(*args, **kwargs)
            if only_verify:
                if not kwargs.get("is_verify", False):
                    return original(*args, **kwargs)
                batch = kwargs["forward_batch"]
                active["target_query_rows"] = batch.input_ids.numel()
            if not profile:
                return original(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            value = original(*args, **kwargs)
            end.record()
            active["events"][stage] = (start, end)
            return value

        setattr(owner, method, call)

    measure(TpModelWorker, "forward_batch_generation", "verify_forward", only_verify=True)
    if profile:
        measure(EagleDraftWorker, "draft", "draft")
        measure(EagleDraftWorker, "_draft_extend_for_decode", "draft_extend")
        measure(EAGLEWorkerV2, "verify", "verify_total")
        measure(eagle_worker_common, "eagle_sample", "accept")
        measure(eagle_worker_common, "commit_mamba_states_after_verify", "state_commit")
