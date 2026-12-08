"""Shadow the Ling drafter around the archived 4K acceptance change."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "pro6000_vllm_lq_fast_f"))
import run_case


def flatten(replay):
    tokens = defaultdict(list)
    for frame in replay["warm_frames"] + replay["timed_frames"]:
        for request, delta in frame.items():
            tokens[request].extend(delta)
    return dict(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(run_case.measure.DEFAULT_BASE))
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import torch
    from vllm.forward_context import get_forward_context
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    import fast_rift
    from rift_indexed_attention import indexed_attention as scalar_attention
    from rift_indices import paged_slots, visible_positions

    read = run_case.read
    history = read(args.prior / "qualification/kda-4096-model.json")
    old, fast = (read(args.prior / history["receipts"][arm] / "model_replay.json")
                 for arm in ("old_f", "fast_f"))
    changed = history["first_differing_round"]["accepted_per_round"]
    assert changed == 48 and flatten(old) == flatten(fast)
    warm = len(fast["warm_frames"])
    # Drafts generated in the previous engine step are verified in this one.
    probe_steps = {6, 7, *(warm + r for r in range(changed - 2, changed + 2))}
    step_number = -1
    sample_rows = None
    pending = None
    observations = []
    native_step = LLMEngine.step
    native_first_pass = SpecDecodeBaseProposer.set_inputs_first_pass
    native_sample = SpecDecodeBaseProposer._sample_draft_tokens
    native_execute = fast_rift.FastTargetGuided.execute
    grouped_attention = fast_rift.indexed_attention

    def step(engine, *pos, **kw):
        nonlocal step_number
        step_number += 1
        return native_step(engine, *pos, **kw)

    def first_pass(proposer, *pos, **kw):
        nonlocal sample_rows
        result = native_first_pass(proposer, *pos, **kw)
        if step_number in probe_steps:
            sample_rows = result[1].clone()
        return result

    def delta(a, b):
        d = torch.where(a == b, 0, (a.float() - b.float()).abs())
        return dict(exact=torch.equal(a, b), unequal=(a != b).sum().item(),
                    max_abs=d.max().item())

    def tensor_sha(tensor):
        return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def execute(state, forward, kwargs, stage, shape):
        nonlocal pending
        result = native_execute(state, forward, kwargs, stage, shape)
        if step_number not in probe_steps or state.active_buffers is None or shape[0] != 2:
            return result
        assert pending is None and isinstance(result, torch.Tensor)
        context = get_forward_context()
        [name] = state.proposer._draft_attn_layer_names
        kv = context.no_compile_layers[name].kv_cache
        slots = context.slot_mapping[name]
        slots = slots[slots >= 0].long().unique()
        page, offset = slots // kv.shape[1], slots % kv.shape[1]
        saved_kv = kv[page, offset].clone()
        chosen = (sample_rows if stage == 0 else slice(None))
        grouped_graph = result[chosen].clone()
        buffers, _ = state.active_buffers
        expected = visible_positions(buffers.history, buffers.history + stage, buffers.remote)
        expected_slots = paged_slots(buffers.table, expected, kv.shape[1])
        assert torch.equal(buffers.logical.long(), expected)
        assert torch.equal(buffers.physical.long(), expected_slots)
        counts = state.fast_read_counts.clone(), state.fast_budget_counts.clone()
        recorded = {}

        def shadow_attention(query, keys, values, logical, physical, positions, requests,
                             scale, *, compensate=False):
            assert compensate and torch.equal(logical.long(), expected)
            assert torch.equal(physical.long(), expected_slots)
            data = query, keys, values, logical, physical, positions, requests, scale
            if "query" not in recorded:
                grouped, grouped_lse = grouped_attention(*data, compensate=True)
                scalar, scalar_lse = scalar_attention(*data)
                recorded.update(query=tensor_sha(query), positions=positions.tolist(),
                                output=delta(grouped, scalar), lse=delta(grouped_lse, scalar_lse))
                return grouped, grouped_lse
            assert tensor_sha(query) == recorded["query"]
            return scalar_attention(*data)

        try:
            with patch.object(fast_rift, "indexed_attention", shadow_attention):
                grouped_eager = forward(**kwargs)[chosen].clone()
                graph_vs_eager_kv = delta(kv[page, offset], saved_kv)
                kv[page, offset] = saved_kv
                scalar_eager = forward(**kwargs)[chosen].clone()
                eager_grouped_vs_scalar_kv = delta(kv[page, offset], saved_kv)
        finally:
            kv[page, offset] = saved_kv
            state.fast_read_counts.copy_(counts[0])
            state.fast_budget_counts.copy_(counts[1])
        pending = (dict(engine_step=step_number, timed_round_zero_based=step_number - warm,
                        stage=stage, requests=list(state.requests), history=buffers.history.tolist(),
                        logical_sha256=tensor_sha(expected), physical_sha256=tensor_sha(expected_slots),
                        indices_exact=True, selected_rows=sample_rows.tolist() if stage == 0 else [0, 1],
                        graph_captured=(stage, shape) in state.graphs,
                        shadow_attention=recorded, graph_vs_eager_kv=graph_vs_eager_kv,
                        graph_vs_scalar_kv=eager_grouped_vs_scalar_kv),
                   grouped_graph, grouped_eager, scalar_eager)
        return result

    def sample(proposer, hidden, metadata):
        nonlocal pending
        result = native_sample(proposer, hidden, metadata)
        if pending is None:
            return result
        record, graph_hidden, group_hidden, scalar_hidden = pending
        pending = None
        assert torch.equal(hidden, graph_hidden) and metadata.all_greedy
        computed = [proposer.model.compute_logits(h) for h in (graph_hidden, group_hidden, scalar_hidden)]
        assert all(torch.isfinite(logits).all() for logits in computed)
        actual = result[0].tolist()
        winners = [logits.argmax(-1).tolist() for logits in computed]
        assert actual == winners[0]
        # Compare the union of winners with scores from each path.
        contenders = [sorted(set(ids)) for ids in zip(*winners)]
        scores = [[{token: row[token].item() for token in ids} for row, ids in zip(logits, contenders)]
                  for logits in computed]
        record.update(graph_vs_eager_hidden=delta(graph_hidden, group_hidden),
                      grouped_vs_scalar_hidden=delta(group_hidden, scalar_hidden),
                      graph_vs_eager_logits=delta(computed[0], computed[1]),
                      grouped_vs_scalar_logits=delta(computed[1], computed[2]),
                      token_graph_grouped_scalar=winners, contender_logits_graph_grouped_scalar=scores)
        observations.append(record)
        return result

    with (patch.object(LLMEngine, "step", step),
          patch.object(SpecDecodeBaseProposer, "set_inputs_first_pass", first_pass),
          patch.object(SpecDecodeBaseProposer, "_sample_draft_tokens", sample),
          patch.object(fast_rift.FastTargetGuided, "execute", execute)):
        run_case.run(SimpleNamespace(model="kda", variant="fast_f", length=4096, batch=2,
                                     repeat=0, check=True, out=args.out, base=args.base))

    replay = read(args.out / "model_replay.json")
    snapshot = read(args.prior / history["receipts"]["fast_f"] / "manifest.json")
    assert read(args.out / "manifest.json")["inputs"] == snapshot["inputs"]
    pivotal = [row for row in observations if row["timed_round_zero_based"] == changed - 1]
    assert [row["stage"] for row in pivotal] == [0, 1, 2]
    run_case.measure.save(args.out / "fixed_input_shadow.json", dict(
        old_and_archived_fast_flat_exact=flatten(old) == flatten(fast),
        fresh_and_archived_fast_rounds_exact=replay == fast,
        fresh_and_archived_fast_flat_exact=flatten(replay) == flatten(fast),
        old_acceptance_change_round_zero_based=changed,
        old_changed_round=old["timed_frames"][changed],
        archived_fast_changed_round=fast["timed_frames"][changed],
        fresh_fast_changed_round=replay["timed_frames"][changed],
        observation_count=len(observations), samples=observations,
    ))


if __name__ == "__main__":
    main()
