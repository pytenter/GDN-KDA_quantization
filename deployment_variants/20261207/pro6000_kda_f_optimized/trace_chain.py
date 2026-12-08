"""Trace the three proposals verified in the pivotal 4K round on real weights."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from diagnose_round import flatten, run_case


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path(run_case.measure.DEFAULT_BASE))
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("original", "grouped", "scalar_chain"), required=True)
    args = cli.parse_args()

    import torch
    from vllm.forward_context import get_forward_context
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    import fast_rift
    import rift_vllm
    from rift_indexed_attention import indexed_attention as scalar_attention

    read = run_case.read
    prior = read(args.prior / "qualification/kda-4096-model.json")
    baseline = "old_f" if args.mode == "original" else "fast_f"
    archived = read(args.prior / prior["receipts"][baseline] / "model_replay.json")
    pivotal = prior["first_differing_round"]["timed_frames"]
    proposal_step = len(archived["warm_frames"]) + pivotal - 1
    steps = -1
    evidence = []
    attn = None
    original_step = LLMEngine.step
    original_sample = SpecDecodeBaseProposer._sample_draft_tokens
    original_execute = fast_rift.FastTargetGuided.execute

    def digest(tensor):
        return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def record_indices(keys, logical, physical):
        # Canonicalize physical-page order into logical-position order. Mask
        # unused candidate suffix entries before hashing the real MLA cache.
        slots = physical.clamp_min(0).long()
        cached = keys[slots // keys.shape[1], slots % keys.shape[1], 0].masked_fill(physical[..., None] < 0, 0)
        return dict(logical_sha256=digest(logical.to(torch.int32)), per_request_cache_sha256=[
            digest(item) for item in cached], valid_counts=(logical >= 0).sum(-1).tolist())

    def step(engine, *pos, **kw):
        nonlocal steps
        steps += 1
        return original_step(engine, *pos, **kw)

    def old_attention(q, k, v, logical, physical, pos, req, scale):
        nonlocal attn
        if steps == proposal_step:
            attn = record_indices(k, logical, physical)
            attn["q_sha256"] = digest(q)
        return scalar_attention(q, k, v, logical, physical, pos, req, scale)

    def execute(state, forward, kwargs, stage, shape):
        nonlocal attn
        result = original_execute(state, forward, kwargs, stage, shape)
        if steps != proposal_step:
            return result
        buffers, _ = state.active_buffers
        [name] = state.proposer._draft_attn_layer_names
        keys, _ = rift_vllm._mla_cache(get_forward_context().no_compile_layers[name])
        if args.mode == "scalar_chain":
            # Preserve this diagnostic branch's own input and cache writes at
            # every subsequent MTP stage. Native sampling sees its result.
            calls, budget = state.fast_read_counts.clone(), state.fast_budget_counts.clone()

            def scalar_only(q, k, v, logical, physical, pos, req, scale, **_):
                return scalar_attention(q, k, v, logical, physical, pos, req, scale)

            with patch.object(fast_rift, "indexed_attention", scalar_only):
                result = forward(**kwargs)
            state.fast_read_counts.copy_(calls)
            state.fast_budget_counts.copy_(budget)
        attn = record_indices(keys, buffers.logical, buffers.physical)
        attn.update(positions_sha256=digest(kwargs["positions"]),
                    incoming_hidden_sha256=digest(kwargs["hidden_states"]))
        return result

    def sample(proposer, hidden, metadata):
        nonlocal attn
        result = original_sample(proposer, hidden, metadata)
        if steps == proposal_step:
            assert metadata.all_greedy and attn is not None
            logits = proposer.model.compute_logits(hidden)
            assert torch.equal(result[0], logits.argmax(-1))
            top, ids = logits.topk(4, dim=-1)
            evidence.append(dict(stage=len(evidence), token=result[0].tolist(),
                                 top_id=ids.tolist(), top_logit=top.tolist(),
                                 sampled_hidden_sha256=digest(hidden), attention=attn))
            attn = None
        return result

    with (patch.object(LLMEngine, "step", step),
          patch.object(SpecDecodeBaseProposer, "_sample_draft_tokens", sample),
          patch.object(rift_vllm, "indexed_attention", old_attention),
          patch.object(fast_rift.FastTargetGuided, "execute", execute)):
        run_case.run(SimpleNamespace(model="kda", variant=baseline, length=4096, batch=2,
                                     repeat=0, check=True, out=args.out, base=args.base))

    replay = read(args.out / "model_replay.json")
    reference = read(args.prior / prior["receipts"][baseline] / "manifest.json")
    assert read(args.out / "manifest.json")["inputs"] == reference["inputs"]
    assert len(evidence) == 3
    common_prefix = (replay["warm_frames"] == archived["warm_frames"] and
                     replay["timed_frames"][:pivotal] == archived["timed_frames"][:pivotal])
    assert common_prefix
    if args.mode != "scalar_chain":
        assert replay == archived
    run_case.measure.save(args.out / "chain.json", dict(
        mode=args.mode, proposal_round_zero_based=pivotal - 1, verified_round_zero_based=pivotal,
        preceding_commits_exact=common_prefix, complete_commits_exact=flatten(replay) == flatten(archived),
        observed_verified=replay["timed_frames"][pivotal], candidates=evidence))


if __name__ == "__main__":
    main()
