"""Bind the existing transactional target to native C128 and restrict only the draft GQA."""
import os
from copy import copy
from pathlib import Path


def row_penalties(seen, candidates):
    # Row j predicts after consuming candidate j. Each row sees the committed
    # history and its own speculative prefix, including repeated candidate IDs once.
    rows = seen.expand(candidates.numel(), -1).clone()
    for j in range(candidates.numel()):
        rows[j:].index_fill_(1, candidates[j:j+1], True)
    return rows


def install():
    import torch
    import spec_adapter as adapter
    if getattr(adapter, "qwen_native_rift", False):
        return
    import gdn_window
    from mixed import ValueBasis
    from study import save_json
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
    from sglang.srt.speculative import eagle_worker_common
    folder = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    arm = os.environ["RIFT_ARM"]

    class NativeWindow(gdn_window.GdnWindow):
        def __init__(self, part, basis, hadamard):
            super().__init__(part, "I", hadamard)
    gdn_window.GdnWindow = NativeWindow
    adapter.ValueBasis = lambda _basis, _matrix: ValueBasis("I")
    native = gdn_window._step_window
    observed = {}

    class CheckedKernel:
        def __getitem__(self, grid):
            run = native[grid]
            def launch(*args, **kwargs):
                codes, scales = args[5:7]
                assert codes.dtype == torch.int8 and scales.dtype == torch.float32
                assert args[16] == "I" and args[18] == 16 and not args[19]
                observed[codes.data_ptr()] = scales.data_ptr()
                return run(*args, **kwargs)
            return launch
    gdn_window._step_window = CheckedKernel()
    adapter.install()

    # Use the existing single-token attention reduction for the four native
    # GQA target verification rows. KV writes and original causal positions are retained.
    if arm != "A":
        from target_rows import install as match_target_rows
        match_target_rows()
    published = False
    forward = ModelRunner.forward
    def evidence(runner, batch, *args, **kwargs):
        nonlocal published
        out = forward(runner, batch, *args, **kwargs)
        manager = adapter.MANAGER
        if manager and runner is manager.runner and not published and (folder/"warmed").is_file():
            checks = []
            for idx, layer in manager.layers.items():
                assert layer.codec.count == 0 and layer.codec.window.dense is None and layer.codec.basis == "I"
                assert layer.part.layout == "col" and layer.live["codes"].shape == (32,128,128)
                assert layer.live["scale"].numel() == 32*128
                fields = [f for _,f in layer.candidates] if arm != "A" else [layer.live]
                assert len(fields) == (4 if arm != "A" else 1)
                for f in fields:
                    assert observed.get(f["codes"].data_ptr()) == f["scale"].data_ptr()
                checks.append(dict(layer=idx,codes=str(layer.live["codes"].dtype),scale=str(layer.live["scale"].dtype),
                    codes_shape=list(layer.live["codes"].shape),scale_shape=list(layer.live["scale"].shape),
                    live_ptr=layer.live["codes"].data_ptr(),kernel_ptrs=[f["codes"].data_ptr() for f in fields]))
            assert len(checks) == 24
            save_json(folder/"physical.json",dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],basis="I",layout="C128",
                      window=16,protected=0,layers=checks,actual_kernel="gdn_window._step_window"))
            published = True
        return out
    ModelRunner.forward = evidence
    if arm != "A":
        # SGLang's later init_lm_head aliases these very same weights. Do it
        # before KV capacity profiling so the estimator doesn't count two copies.
        original_init = EagleDraftWorker.__init__
        def share(worker, *args, **kwargs):
            original_init(worker, *args, **kwargs)
            model = worker.draft_runner.model
            assert type(model).__name__ == "Qwen3_5ForCausalLMMTP"
            embed, head = worker.target_worker.model_runner.model.get_embed_and_head()
            model.set_embed_and_head(embed, head)
            e, h = model.get_embed_and_head()
            assert e.data_ptr() == embed.data_ptr() and h.data_ptr() == head.data_ptr()
            save_json(folder/"mtp-weights.json",dict(model=type(model).__name__,shared_embedding=True,
                       shared_lm_head=True,embedding_dtype=str(e.dtype),head_dtype=str(h.dtype)))
        EagleDraftWorker.__init__ = share

        # The upstream batch-wide relaxed penalty omits some committed and
        # proposed tokens. The historical Qwen scorer samples with presence
        # applied to generated IDs only. Use the native strict acceptance kernel.
        state = {}
        prefill = EagleDraftWorker._draft_extend_for_prefill
        def reset(worker, batch, *args, **kwargs):
            state.clear()
            return prefill(worker, batch, *args, **kwargs)
        EagleDraftWorker._draft_extend_for_prefill = reset
        original_sample = eagle_worker_common.eagle_sample
        def sample(spec, batch, output, grammar_mask=None):
            if batch.forward_mode.is_idle():
                return original_sample(spec,batch,output,grammar_mask)
            assert len(batch.reqs) == 1 and spec.tree_topk == 1 and grammar_mask is None
            params = batch.reqs[0].sampling_params
            penalty = params.presence_penalty
            if not penalty:
                return original_sample(spec,batch,output,grammar_mask)
            assert penalty == 1.5 and params.frequency_penalty == 0 and params.repetition_penalty == 1
            logits = output.next_token_logits
            chain = spec.draft_token.reshape(-1).long()
            assert chain.numel() == logits.shape[0] == 4
            if "seen" not in state:
                state["seen"] = torch.zeros(logits.shape[-1],device=logits.device,dtype=torch.bool)
            seen = state["seen"]
            masked = row_penalties(seen, chain)
            modified = copy(output)
            modified.next_token_logits = logits - masked.to(logits.dtype)*penalty
            local = copy(batch)
            local.sampling_info = copy(batch.sampling_info)
            local.sampling_info.acc_additive_penalties = None
            assert local.sampling_info.acc_scaling_penalties is None and local.sampling_info.logit_bias is None
            assert local.sampling_info.sampling_seed is not None
            pred, lengths, index = original_sample(spec,local,modified,grammar_mask)
            n = torch.arange(chain.numel(),device=chain.device) < lengths.reshape(1)
            slots = torch.where(n, index.reshape(-1).long(), 0)
            seen.index_fill_(0, chain.index_select(0, slots), True)
            if "sampled" not in state and (folder/"warmed").is_file():
                state["sampled"] = True
                if not (folder/"presence.json").is_file():
                    save_json(folder/"presence.json",dict(seed=int(local.sampling_info.sampling_seed.item()),
                        presence=penalty,scope="committed output and per-row causal proposal prefix",threshold=1.0))
            return pred,lengths,index
        eagle_worker_common.eagle_sample = sample
        import draft
        draft.install()
    adapter.qwen_native_rift = True
