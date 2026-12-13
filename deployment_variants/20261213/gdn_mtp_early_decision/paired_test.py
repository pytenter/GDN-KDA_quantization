"""Fork genuine NEXTN rounds from a shared, continuously generated prefix."""

from collections import defaultdict
from copy import copy
from functools import wraps
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import attention
import draft_grouped
from prepare import CAP, DEPTHS
from runner import write


def output_limit(tokens, remaining, stops):
    shown = tokens[:remaining]
    for i, token in enumerate(shown):
        if token in stops:
            return shown[:i+1], "eos"
    return shown, "length" if len(tokens) >= remaining else None


class Snapshot:
    """The mutable request state plus candidate-write slots for both KV pools."""

    def __init__(self, torch, worker, batch, prefix, target_layers, draft_layer, full_audit):
        self.torch = torch
        self.req, = batch.reqs
        self.prefix = prefix
        self.full_audit = full_audit
        req_pool = worker.req_to_token_pool
        self.req_row = req_pool.req_to_token[int(batch.req_pool_indices[0])]
        slot = int(req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices))[0])
        self.slot = slot
        self.allocator = worker.token_to_kv_pool_allocator
        assert self.allocator.page_size == 1
        assert self.req.kv.kv_allocated_len >= prefix + 8
        self.prefix_pages = self.req_row[:prefix].clone()
        suffix = self.req_row[prefix:prefix+8].long()
        self.suffix_pages = suffix.clone()
        assert bool((suffix > 0).all()) and len(suffix.unique()) == 8
        assert not bool(torch.isin(suffix, self.prefix_pages.long()).any())
        self.request_cursors = self.host_cursors()
        self.pool = req_pool.mamba_pool
        assert self.pool.linear_replayssm_cache_len == 16 and not self.pool.replayssm_spec_fold
        cache = self.pool.mamba_cache
        self.cursors = tuple(getattr(self.pool, f"replayssm_{key}")[slot]
                             for key in ("write_pos", "cache_base", "is_flush"))
        self.initial_ring = self.ring()
        assert self.initial_ring[2] or self.initial_ring[0] + 8 <= 16
        state = [item[:, slot] for item in cache.conv] + [cache.temporal[:, slot]]
        state.extend(getattr(cache, f"replayssm_{name}")[:, slot]
                     for name in ("d", "k", "g", "rawv", "rawk", "beta"))
        state.extend(self.cursors)
        state.extend(self.pool._intermediate_conv_window_phys)
        self.state = [(value, value.clone()) for value in state]

        kv = worker.target_worker.model_runner.token_to_kv_pool
        draft_kv = worker.draft_worker.draft_runner.token_to_kv_pool
        self.kv_buffers = [value for layer in target_layers for value in kv.get_kv_buffer(layer)]
        self.kv_buffers.extend(draft_kv.get_kv_buffer(draft_layer))
        assert len(self.kv_buffers) == 18 and all(x.dtype == torch.bfloat16 for x in self.kv_buffers)
        check_pos = torch.linspace(0, prefix-1, 25, device=suffix.device).long()
        self.check_pages = self.prefix_pages[check_pos].long()
        self.suffix = [(value, value[suffix].clone()) for value in self.kv_buffers]
        self.kv_checks = [value[self.check_pages].clone() for value in self.kv_buffers]
        h = sha256()
        for value in [saved for _,saved in self.state] + self.kv_checks:
            h.update(str(value.dtype).encode())
            h.update(value.reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
        self.sha256 = h.hexdigest()
        self.full_sha256 = self.full_kv_hash() if full_audit else None

    def full_kv_hash(self):
        h = sha256()
        pages = self.prefix_pages.long()
        for value in self.kv_buffers:
            h.update(value[pages].reshape(-1).contiguous().view(self.torch.uint8).cpu().numpy())
        return h.hexdigest()

    def host_cursors(self):
        req = self.req
        return (req.kv.kv_allocated_len, req.kv.kv_committed_len, req.decode_batch_idx,
                len(req.output_ids), self.allocator.available_size())

    def ring(self):
        return tuple(value.item() for value in self.cursors)

    def restore(self):
        self.req_row[self.prefix:self.prefix+8].copy_(self.suffix_pages)
        for dst, src in self.state:
            dst.copy_(src)
        for buffer, saved in self.suffix:
            buffer[self.suffix_pages] = saved

    def check(self):
        assert self.host_cursors() == self.request_cursors
        assert self.torch.equal(self.req_row[:self.prefix], self.prefix_pages)
        assert all(self.torch.equal(buffer[self.check_pages], expected)
                   for buffer, expected in zip(self.kv_buffers, self.kv_checks, strict=True))
        assert all(self.torch.equal(dest, saved) for dest, saved in self.state)
        if self.full_audit:
            assert self.full_kv_hash() == self.full_sha256


def install(plan, output: Path, qualification, collector=None, runtime_factory=None):
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative import eagle_utils
    from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    targets = {}
    extend = {}
    attention.WIDTH = 8
    attention.SPLITS = 32
    attention.install("grouped", output, False)
    draft_grouped.install(extend)
    if collector is not None and collector.phase != "discover":
        collector.install()

    plans = {rec["key"]: (rec, {x["position"]: x for x in rec["samples"]})
             for rec in plan["prompts"]}
    observations = defaultdict(dict)
    active = None
    runtime_states = {}
    warmed_groups = set()

    base_init = TritonAttnBackend.__init__
    init_graphs = EAGLEWorkerV2.init_cuda_graphs
    base_forward = EAGLEWorkerV2.forward_batch_generation
    base_verify = EAGLEWorkerV2.verify
    get_state = Scheduler.get_internal_state
    reserve = eagle_utils.get_alloc_reserve_per_decode

    def wide_reservation():
        # The canonical scheduler runs at k=3. Reserve the eight valid
        # candidate slots plus the normal overlap margin for replay branches.
        return max(reserve(), 16)

    eagle_utils.get_alloc_reserve_per_decode = wide_reservation

    @wraps(base_init)
    def init_backend(self, model_runner, skip_prefill=False, kv_indptr_buf=None):
        base_init(self, model_runner, skip_prefill, kv_indptr_buf)
        if not hasattr(self, "replay_verify_seen"):
            return
        native = self.verify_shared_kv_fwd

        @wraps(native)
        def observe(*args, **kwargs):
            result = native(*args, **kwargs)
            if self.replay_verify_layer == 3 and torch.cuda.is_current_stream_capturing():
                _, _, _, _, _, _, qo, kv, idx, mask, causal, mp, width, *_ = args
                assert causal
                targets[width] = dict(qo=qo, kv=kv, indices=idx, mask=mask, mp=mp)
            return result

        self.verify_shared_kv_fwd = observe

    def apply(worker, k):
        attention.WIDTH = k+1
        worker.apply_runtime_state(runtime_states[k])
        assert worker.adaptive_controller is None and worker.speculative_num_steps == k

    @wraps(init_graphs)
    def initialize_graphs(self):
        assert self.adaptive_controller is None and self.speculative_num_steps == 7
        init_graphs(self)
        draft = self.draft_worker
        target = self.target_worker.model_runner
        runtime_states[7] = SpecRuntimeState(
            7,8,draft.draft_attn_backend,draft.cuda_graph_runner,target.attn_backend,
            target.decode_cuda_graph_runner,draft.draft_extend_attn_backend,
            draft.cuda_graph_runner_for_draft_extend,
        )
        for k in DEPTHS[:-1]:
            attention.WIDTH = k+1
            runtime_states[k] = self.build_adaptive_runtime_state(k,k+1,cuda_graph_bs=[1])
        assert set(targets) == set(extend) == {k+1 for k in DEPTHS}
        apply(self,3)
        print("PAIRED_GRAPHS_READY", sorted(runtime_states), flush=True)

    def instrument_graph(owner, name):
        native = owner.execute

        @wraps(native)
        def execute(self, batch, *args, **kwargs):
            result = native(self, batch, *args, **kwargs)
            if active is not None:
                active["graphs"][name] = (self.raw_bs, self.bs)
            return result

        owner.execute = execute

    @wraps(base_verify)
    def verify(self, batch, *args, **kwargs):
        if active is None:
            return base_verify(self, batch, *args, **kwargs)
        info = batch.spec_info
        if active["forced"] is not None:
            info.draft_token.copy_(info.draft_token.new_tensor(active["forced"]))
        active["candidates"] = info.draft_token
        active["positions"] = info.positions
        active["tree"] = (info.retrieve_index, info.retrieve_next_token, info.retrieve_next_sibling)
        if active["capture_draft"]:
            # Native graph workspaces may be reused by target verify or
            # draft extend. This branch is separate from the formal timings.
            active["draft_signals"] = collector.probe_draft(self.speculative_num_steps,info.draft_token.tolist())
        result = base_verify(self, batch, *args, **kwargs)
        active["target_slots"] = batch.out_cache_loc
        return result

    def clone_tensors(obj):
        cloned = copy(obj)
        for key, value in vars(obj).items():
            if torch.is_tensor(value):
                setattr(cloned,key,value.clone())
        return cloned

    def run_round(worker, batch, snapshot, k, forced=None, capture_draft=False):
        nonlocal active
        apply(worker,k)
        snapshot.restore()
        trial = clone_tensors(batch)
        trial.spec_info = clone_tensors(batch.spec_info)
        active = dict(forced=forced,graphs={},capture_draft=capture_draft)
        torch.cuda.synchronize()
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        start = perf_counter_ns()
        try:
            gpu_start.record()
            result = base_forward(worker, trial)
            gpu_end.record()
            torch.cuda.synchronize()
            elapsed = perf_counter_ns()-start
            proof = active
        finally:
            active = None
        width = k+1
        assert result.can_run_cuda_graph and result.speculative_num_draft_tokens == width
        assert proof["graphs"] == {"draft": (1,1), "target": (1,1), "extend": (1,1)}, proof["graphs"]
        graph = worker.target_worker.model_runner.decode_cuda_graph_runner
        assert graph.raw_num_token == width
        draft_graph = worker.draft_worker.cuda_graph_runner_for_draft_extend
        assert draft_graph.captured_req_width == width
        n, = result.accept_lens.tolist()
        assert 1 <= n <= width
        prefix = snapshot.prefix
        assert result.new_seq_lens.tolist() == [prefix+n]
        assert proof["positions"].tolist() == list(range(prefix,prefix+width))
        assert torch.equal(proof["target_slots"], snapshot.suffix_pages[:width])
        tree_ids, tree_next, tree_sibling = [x.reshape(-1).tolist() for x in proof["tree"]]
        assert tree_ids == list(range(width)) and tree_next == list(range(1,width)) + [-1]
        assert tree_sibling == [-1]*width
        for bound in (targets[width],extend[width]):
            assert bound["qo"].tolist() == [0,width] and bound["kv"].tolist() == [0,prefix]
            assert torch.equal(bound["indices"][:prefix], snapshot.prefix_pages)
        target = targets[width]
        if qualification and target["mask"] is not None:
            begin,end = target["mp"].tolist()
            mask = target["mask"][begin:end].view(width,prefix+width).bool()
            assert mask[:,:prefix].all() and torch.equal(mask[:,prefix:],torch.ones_like(mask[:,prefix:]).tril())
        wp, origin, flush = snapshot.initial_ring
        expected_wp = n if flush else wp+n
        expected_origin = (origin+wp)%16 if flush else origin
        assert snapshot.ring() == (expected_wp,expected_origin,int(expected_wp+2*width>16))
        candidates = proof["candidates"].tolist()
        tokens = result.next_token_ids.reshape(-1)[:n].tolist()
        assert len(candidates) == width and tokens[:-1] == candidates[1:n]
        assert n == width or tokens[-1] != candidates[n]
        if forced is not None:
            assert candidates == forced
        record = dict(k=k, wall_ns=elapsed, gpu_interval_ms=gpu_start.elapsed_time(gpu_end), candidates=candidates, raw_output=tokens,
                      accepted=n-1, graph_width=width, state_after=snapshot.ring())
        if capture_draft:
            record["_draft_signals"] = proof["draft_signals"]
        return record

    @wraps(base_forward)
    def forward(self, batch, *args, **kwargs):
        if not batch.forward_mode.is_decode() or len(batch.reqs) != 1:
            return base_forward(self,batch,*args,**kwargs)
        req, = batch.reqs
        item = plans.get(req.rid)
        if item is None:
            return base_forward(self,batch,*args,**kwargs)
        prompt, samples = item
        prefix = int(batch.seq_lens[0])
        position = prefix-prompt["prompt_tokens"]+1
        sample = samples.get(position)
        if sample is None:
            result = base_forward(self,batch,*args,**kwargs)
            if collector is not None and position < prompt.get("archived_output_tokens", CAP):
                collector.canonical(self,batch,result,prefix,position,samples)
            return result
        assert self.speculative_num_steps == 3 and not batch.has_grammar
        assert not req.sampling_params.ignore_eos and not req.sampling_params.stop_strs
        assert batch.spec_info.bonus_tokens.tolist() == [sample["anchor"]]
        assert position not in observations[req.rid]
        snapshot = Snapshot(torch,self,batch,prefix,attention.LAYERS,extend[4]["layer"],qualification)
        stops = set(req.sampling_params.stop_token_ids or ()) | set(req.eos_token_ids or ())
        if req.tokenizer is not None:
            stops.update(req.tokenizer.additional_stop_token_ids or ())
            stops.add(req.tokenizer.eos_token_id)
        remaining = CAP-position
        runs = []
        if prompt["group"] not in warmed_groups:
            for k in DEPTHS:
                run_round(self,batch,snapshot,k)
            warmed_groups.add(prompt["group"])
            print("PAIRED_LONG_WARM", prompt["group"], sorted(DEPTHS), flush=True)
        # Rotate the actual depth order at each prefix and reverse alternate repeats.
        offset = prompt["index"]+list(samples).index(position)
        for rep in range(plan["repeats"]):
            order = list(DEPTHS if rep % 2 == 0 else reversed(DEPTHS))
            shift = (offset+2*rep) % len(order)
            for index, k in enumerate(order[shift:]+order[:shift]):
                row = run_round(self,batch,snapshot,k)
                row["output"], row["stop"] = output_limit(row["raw_output"],remaining,stops)
                row.update(repeat=rep, order=index)
                runs.append(row)

        widest = next(r["candidates"] for r in runs if r["k"] == 7)
        draft_signals = None
        if collector is not None:
            diagnostic = run_round(self,batch,snapshot,7,capture_draft=True)
            assert diagnostic["candidates"]==widest
            draft_signals = diagnostic["_draft_signals"]
        fixed = {}
        for row in runs:
            n = row["k"]+1
            forced = tuple(row["candidates"] + widest[n:])
            if forced not in fixed:
                fixed[forced] = run_round(self,batch,snapshot,7,forced=list(forced))
            result = fixed[forced]
            ref = result["raw_output"][:n]
            row["reference_raw_output"] = ref
            row["reference_accepted"] = len(ref)-1
            row["reference_output"], row["reference_stop"] = output_limit(ref,remaining,stops)
            a,b = row["output"],row["reference_output"]
            row["first_fork"] = next((j for j,(x,y) in enumerate(zip(a,b),1) if x != y),
                                     min(len(a),len(b))+1 if len(a) != len(b) else None)

        apply(self,3)
        snapshot.restore()
        snapshot.check()
        output_base = base_forward(self,batch,*args,**kwargs)
        n, = output_base.accept_lens.tolist()
        base_ids = output_base.next_token_ids.reshape(-1)[:n].tolist()
        assert all(r["raw_output"] == base_ids for r in runs if r["k"] == 3)
        if collector is not None:
            assert draft_signals is not None
            collector.sample(req.rid,position,*draft_signals,snapshot.initial_ring,widest)
            collector.canonical(self,batch,output_base,prefix,position,samples)
        observations[req.rid][position] = dict(
            **sample, prefix_kv_rows=prefix, physical_ring=list(snapshot.initial_ring),
            request_slot=snapshot.slot,snapshot_sha256=snapshot.sha256,
            qualification_full_kv_sha256=snapshot.full_sha256,
            reference_evaluations=len(fixed),
            rounds=runs, eos_token_ids=sorted(x for x in stops if x is not None),
        )
        return output_base

    @wraps(get_state)
    def export(self,*args,**kwargs):
        result = get_state(self,*args,**kwargs)
        for rid, items in observations.items():
            if items:
                write(output/"prefixes"/f"{rid}.json", list(items.values()))
        observations.clear()
        if collector is not None:
            collector.export()
        write(output/"graphs.json",dict(
            target_widths=sorted(targets), draft_extend_widths=sorted(extend),
            target_split_count=32, draft_extend_split_count=32, real_and_graph_batch=1,
            adaptive_controller=False, ring=16, long_warm_groups=sorted(warmed_groups),
        ))
        return result

    TritonAttnBackend.__init__ = init_backend
    EAGLEWorkerV2.init_cuda_graphs = initialize_graphs
    EAGLEWorkerV2.forward_batch_generation = forward
    EAGLEWorkerV2.verify = verify
    Scheduler.get_internal_state = export
    instrument_graph(EAGLEDraftCudaGraphRunner,"draft")
    instrument_graph(DecodeCudaGraphRunner,"target")
    instrument_graph(EAGLEDraftExtendCudaGraphRunner,"extend")
    if runtime_factory is not None:
        runtime_factory(apply,run_round,extend)
