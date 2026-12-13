"""Freeze live post-RoPE Q/K/V and the native physical pages from one trajectory."""

from functools import wraps
from hashlib import sha256
from pathlib import Path

from trace_rounds import REQUEST_PREFIX


POINTS = (10240, 40960, 81920)
LAYER = 3


def install(output: Path):
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from runner import write

    init = TritonAttnBackend.__init__
    forward = TpModelWorker.forward_batch_generation
    run = Scheduler.run_batch
    finish = Scheduler.get_internal_state
    saved = {}
    graph_input = {}
    marker = None

    @wraps(init)
    def initialize(self, runner, *args, **kwargs):
        init(self, runner, *args, **kwargs)
        if runner.is_draft_worker or not hasattr(self, "replay_verify_seen"):
            return
        assert self.use_verify_shared_kv and self.page_size == 1
        native = self.verify_shared_kv_fwd

        @wraps(native)
        def clone_inputs(*values, **opts):
            result = native(*values, **opts)
            if self.replay_verify_layer == LAYER and torch.cuda.is_current_stream_capturing():
                q, k, v, out = values[:4]
                assert q.shape == (4, 16, 256)
                graph_input.update(q=q.clone(), k=k.clone(), v=v.clone(), out=out.clone(),
                                   metadata=values[4:], options=opts)
            return result

        self.verify_shared_kv_fwd = clone_inputs

    @wraps(run)
    def through(self, batch, *args, **kwargs):
        nonlocal marker
        if batch.forward_mode.is_decode() and len(batch.reqs) == 1:
            req = batch.reqs[0]
            if req.rid.startswith(REQUEST_PREFIX):
                n = len(req.output_ids)
                marker = next((h for h in POINTS if h not in saved and h - 128 <= n <= h - 20), None)
        try:
            return run(self, batch, *args, **kwargs)
        finally:
            marker = None

    def gather(cache, locations):
        shape = (locations.numel(), *cache.shape[1:])
        result = torch.empty(shape, dtype=cache.dtype, device="cpu")
        for i, chunk in enumerate(locations.split(4096)):
            result[i * 4096:i * 4096 + chunk.numel()].copy_(cache.index_select(0, chunk).cpu())
        return result

    @wraps(forward)
    def observe(self, *args, **kwargs):
        result = forward(self, *args, **kwargs)
        if marker is None or not kwargs.get("is_verify"):
            return result
        batch = kwargs["forward_batch"]
        graph = self.model_runner.decode_cuda_graph_runner
        assert result.can_run_cuda_graph and graph.bs == graph.raw_bs == 1 and graph.raw_num_token == 4
        keys, values, qo, kv, indices, mask, causal, mp, width, ks, vs, scale = graph_input["metadata"]
        n = int(kv[1])
        assert int(kv[0]) == 0 and n == int(batch.seq_lens[0]) and qo.tolist() == [0, 4]
        assert marker - 128 <= n - 178 + 1 < marker
        assert causal and width == 4 and keys.dtype == values.dtype == torch.bfloat16
        assert ks == vs == 1.0 and graph_input["options"]["sliding_window_size"] == -1
        prefix = indices[:n].long()
        suffix = batch.out_cache_loc.long()
        pool = self.model_runner.req_to_token_pool
        slot = int(batch.req_pool_indices[0])
        slots = torch.cat((prefix, suffix))
        assert torch.equal(slots, pool.req_to_token[slot, :n + 4])
        assert slots.unique().numel() == n + 4
        assert torch.equal(keys[suffix], graph_input["k"]) and torch.equal(values[suffix], graph_input["v"])
        packed_mask = None
        if mask is not None:
            start, stop = mp.tolist()
            packed_mask = mask[start:stop].view(4, n + 4).bool().cpu()
            assert packed_mask[:, :n].all()
            assert torch.equal(packed_mask[:, n:], torch.ones_like(packed_mask[:, n:]).tril())
        def digest(tensor):
            return sha256(memoryview(tensor.contiguous().numpy())).hexdigest()

        snapshot = dict(
            point=marker, history=n, output_before_verify=n - 178 + 1, layer=LAYER,
            batch=1, query_rows=4, padding=0, page_size=1, cache_rows=keys.shape[0],
            positions=batch.positions.tolist(), candidate_ids=batch.input_ids.tolist(), score_scale=scale,
            slots=slots.cpu(), mask=packed_mask, q=graph_input["q"].cpu(), k=graph_input["k"].cpu(),
            v=graph_input["v"].cpu(), captured_group16=graph_input["out"].cpu(),
            keys=gather(keys, slots), values=gather(values, slots),
        )
        snapshot["physical_indices_sha256"] = digest(snapshot["slots"])
        path = output / f"point-{marker}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(path)
        saved[marker] = {name: snapshot[name] for name in (
            "point", "history", "output_before_verify", "layer", "batch", "query_rows", "padding",
            "page_size", "cache_rows", "positions", "candidate_ids", "physical_indices_sha256")}
        write(output / "snapshots.json", saved)
        print("REAL_ATTENTION_SNAPSHOT", marker, n, snapshot["positions"], flush=True)
        return result

    @wraps(finish)
    def receipt(self, *args, **kwargs):
        result = finish(self, *args, **kwargs)
        if saved:
            write(output / "snapshots.json", saved)
        return result

    TritonAttnBackend.__init__ = initialize
    TpModelWorker.forward_batch_generation = observe
    Scheduler.run_batch = through
    Scheduler.get_internal_state = receipt
