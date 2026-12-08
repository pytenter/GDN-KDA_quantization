"""Out-of-band target verify top-k and accepted-output provenance."""
from collections import defaultdict

import torch

LOGITS = {}
SUBMISSIONS = defaultdict(list)
COMMITS = []


def install():
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend

    original = ModelRunner.forward
    def forward(self, batch, *args, **kwargs):
        result = original(self, batch, *args, **kwargs)
        if self.is_draft_worker or not batch.forward_mode.is_target_verify():
            return result
        n = batch.batch_size
        fp = result.logits_output.next_token_logits
        assert fp.shape[0] == n*4
        values, ids = torch.topk(fp.float(), k=4, dim=-1)
        greedy=fp.argmax(dim=-1).reshape(n,4).tolist()
        vals = values.reshape(n,4,4).tolist()
        toks = ids.reshape(n,4,4).tolist()
        candidates = batch.input_ids.reshape(n,4).tolist()
        positions = batch.positions.reshape(n,4).tolist()
        requests = batch.req_pool_indices.tolist()
        for rid,candidate,position,top,score,winners in zip(requests,candidates,positions,toks,vals,greedy):
            LOGITS[rid]=dict(candidate=candidate,position=position,top=top,score=score,winners=winners)
        return result
    ModelRunner.forward = forward
    commit=HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    def observed_commit(backend,last_correct_step_indices,*args,**kwargs):
        index=last_correct_step_indices
        result=commit(backend,index,*args,**kwargs)
        from state_adapter import MANAGER
        linear=backend.linear_attn_backend
        slots=linear.forward_metadata.mamba_cache_indices[:index.numel()].tolist()
        chosen=index.tolist()
        checked=False
        if MANAGER is not None and MANAGER.pool is linear.req_to_token_pool:
            layers=MANAGER.layers
            verify=(next(iter(layers.values())),list(layers.values())[-1])
            for r,(slot,branch) in enumerate(zip(slots,chosen)):
                if slot<=0 or branch<0:continue
                for layer in verify:
                    stage=r+layer.capacity*branch
                    for field in layer.live.field_names:
                        assert torch.equal(getattr(layer.live,field)[slot],getattr(layer.staged,field)[stage]),(field,slot,branch)
            checked=True
        else:
            caches=linear.req_to_token_pool.get_speculative_mamba2_params_all_layers()
            if caches.intermediate_ssm is not None and linear.accept_lens_pool is None:
                for r,(slot,branch) in enumerate(zip(slots,chosen)):
                    if slot<=0 or branch<0:continue
                    for layer in (0,caches.temporal.shape[0]-1):
                        assert torch.equal(caches.temporal[layer,slot],caches.intermediate_ssm[layer,r,branch]),(layer,slot,branch)
                checked=True
        COMMITS.append(dict(physical_slots=slots,selected_verify_steps=chosen,checked_physical_payload=checked))
        return result
    HybridLinearAttnBackend.update_mamba_state_after_mtp_verify = observed_commit


def consume(batch, result):
    lengths=result.accept_lens.tolist()
    for req, cap in zip(batch.reqs,lengths):
        slot=req.kv.req_pool_idx
        if slot not in LOGITS:
            continue
        observed=LOGITS.pop(slot)
        assert all(1<=cap<=4 for cap in lengths)
        start=len(req.output_ids)-cap
        for j,emitted in enumerate(req.output_ids[start:]):
            row=dict(output_index=start+j, emitted=emitted, accepted=j<cap-1,
                     absolute_input_position=observed["position"][j], target_input=observed["candidate"][j],
                     greedy_target_top=observed["top"][j], greedy_target_logit=observed["score"][j])
            SUBMISSIONS[req.rid].append(row)
            assert emitted==observed["winners"][j]
