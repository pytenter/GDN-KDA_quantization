"""Replay legacy selections and strict target acceptance on the same live inputs."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import os

import batch_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path(batch_case.measure.DEFAULT_BASE))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--length",type=int,choices=(4096,8192),required=True)
    args=parser.parse_args()
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_USE_BREAKABLE_CUDAGRAPH="0", HF_HUB_OFFLINE="1")

    import torch
    import batched_refresh
    from fast_rift import FastTargetGuided
    from vllm.forward_context import get_forward_context
    from vllm.v1.sample.rejection_sampler import RejectionSampler
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    rank = batched_refresh.serial_rank
    start, execute = FastTargetGuided.start, FastTargetGuided.execute
    sample = SpecDecodeBaseProposer._sample_draft_tokens
    reject = RejectionSampler.forward
    shadow_selection = None
    old_rank_outputs = []
    candidates = []
    waiting = None
    validated = []
    stages = []

    def shadow_rank(*pos,**kw):
        result=rank(*pos,**kw)
        old_rank_outputs.append(result)
        return result

    def mark(state,bound):
        nonlocal shadow_selection
        shadow_selection=None
        old_rank_outputs.clear()
        prior=getattr(state,"batched_refresh_cohort",None)
        if prior is None or len(validated)>=6:
            return start(state,bound)
        selected=prior.rank.selected.clone()
        result=start(state,bound)
        if old_rank_outputs:
            n=len(old_rank_outputs)
            index=prior.rank.active[:n].long()
            selected.index_copy_(0,index,torch.stack(old_rank_outputs))
            assert torch.equal(selected,prior.rank.selected)
            shadow_selection=selected
        return result

    def shadow_forward(state, forward, kwargs, stage, shape):
        output=execute(state,forward,kwargs,stage,shape)
        if shadow_selection is None:
            return output
        buffers,_=state.active_buffers
        [name]=state.proposer._draft_attn_layer_names
        context=get_forward_context()
        slots=context.slot_mapping[name]
        slots=slots[slots>=0].long().unique()
        cache=context.no_compile_layers[name].kv_cache
        page,offset=slots//cache.shape[1],slots%cache.shape[1]
        expected_kv=cache[page,offset].clone()
        expected_indices=buffers.physical.clone()
        read,budget=state.fast_read_counts.clone(),state.fast_budget_counts.clone()
        sampled=state._sampled_counts.clone()
        choice=state._sampled[len(state.requests)][0] if stage==0 else slice(None)
        expected_hidden=output[choice].clone()
        assert torch.equal(buffers.remote,shadow_selection)
        buffers.remote.copy_(shadow_selection)
        try:
            legacy_hidden=forward(**kwargs)[choice].clone()
            assert torch.equal(cache[page,offset],expected_kv)
            assert torch.equal(buffers.physical,expected_indices)
        finally:
            cache[page,offset]=expected_kv
            state.fast_read_counts.copy_(read)
            state.fast_budget_counts.copy_(budget)
            state._sampled_counts.copy_(sampled)
        a,b=(state.proposer.model.compute_logits(h) for h in (expected_hidden,legacy_hidden))
        assert torch.isfinite(a).all() and torch.equal(a,b)
        candidates.append(b.argmax(-1).clone())
        stages.append(dict(stage=stage,requests=shape[0],logits_exact=True,physical_slots_exact=True,kv_writes_exact=True))
        return output

    def check_sample(proposer,hidden,metadata):
        nonlocal waiting
        result=sample(proposer,hidden,metadata)
        if shadow_selection is not None:
            assert metadata.all_greedy and torch.equal(result[0],candidates[-1])
            if len(candidates)==3:
                assert waiting is None
                waiting=torch.stack(candidates,dim=-1)
                candidates.clear()
        return result

    def check_accept(sampler,metadata,probs,logits,sampling_metadata):
        nonlocal waiting
        if waiting is None:
            return reject(sampler,metadata,probs,logits,sampling_metadata)
        assert sampling_metadata.all_greedy and probs is None
        ids = waiting.reshape(-1)
        assert torch.equal(metadata.draft_token_ids,ids)
        serial_meta=replace(metadata,draft_token_ids=ids.to(metadata.draft_token_ids.dtype))
        original_logits=logits.clone()
        observed=reject(sampler,metadata,probs,logits,sampling_metadata)
        expected=reject(sampler,serial_meta,None,original_logits,sampling_metadata)
        assert torch.equal(observed.sampled_token_ids,expected.sampled_token_ids)
        n=(observed.sampled_token_ids>=0).sum(-1)-1
        assert ((n>=0)&(n<=3)).all()
        validated.append(dict(requests=len(n),selected_drafts_exact=True,accepted_lengths_exact=True,
                              committed_token_ids_exact=True,accepted_lengths=n.tolist()))
        waiting=None
        return observed

    with (patch.object(batched_refresh,"serial_rank",shadow_rank),
          patch.object(FastTargetGuided,"start",mark),
          patch.object(FastTargetGuided,"execute",shadow_forward),
          patch.object(SpecDecodeBaseProposer,"_sample_draft_tokens",check_sample),
          patch.object(RejectionSampler,"forward",check_accept)):
        batch_case.run(SimpleNamespace(base=args.base,out=args.out,arm="batched",mode="check",
                                       length=args.length,batch=64,repeat=0))
    assert len(validated)==6 and len(stages)==18 and waiting is None
    batch_case.measure.save(args.out/"same_input.json",dict(batch=64,length=args.length,
         sampler="native greedy reject/accept on identical target logits",validated=validated,stages=stages))


if __name__=="__main__":
    main()
