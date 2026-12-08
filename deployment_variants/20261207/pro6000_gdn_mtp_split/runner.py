"""Capture live MTP inputs, branch proposals, and score fixed GDN prefixes."""

import argparse
from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "pro6000_gdn_acceptance"))
import replay as base


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def key(row):
    return row["request_id"], row["generated_tokens"]


def write_rows(path, records):
    with path.open("x") as stream:
        for entry in records:
            stream.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")


class NativeInputs:
    """Log the sampled proposal row before the proposer shifts IDs or writes KV."""

    def __init__(self, resolve, selection=None):
        self.resolve = resolve
        self.selection = selection
        self.hidden = {}
        self.inputs = {}
        self.sequences = {}
        self.runner = None

    def install(self):
        from functools import wraps
        from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        run = GPUModelRunner.propose_draft_token_ids
        propose = SpecDecodeBaseProposer.propose
        signature = inspect.signature(propose)
        probe = self

        @wraps(run)
        def run_hook(runner, *args, **kwargs):
            probe.runner = runner
            try:
                return run(runner, *args, **kwargs)
            finally:
                probe.runner = None

        @wraps(propose)
        def propose_hook(proposer, *args, **kwargs):
            if probe.runner is None:
                return propose(proposer, *args, **kwargs)
            bound = signature.bind(proposer, *args, **kwargs)
            bound.apply_defaults()
            a = bound.arguments
            selected = a["token_indices_to_sample"]
            cad = a["common_attn_metadata"]
            if selected is None:
                selected = cad.query_start_loc[1:] - 1
            pos = a["target_positions"]
            pos = pos[0] if pos.ndim == 2 else pos
            ids = a["next_token_ids"].flatten().tolist()
            locations = pos.index_select(0, selected.long()).tolist()
            keys = probe.resolve(probe.runner, ids, locations)
            if any(item is not None for item in keys):
                hidden = a["target_hidden_states"].index_select(0, selected.long()).detach().cpu()
                target_ids = a["target_token_ids"].index_select(0, selected.long()).tolist()
                for i, item in enumerate(keys):
                    if item is not None:
                        assert item not in probe.hidden
                        probe.hidden[item] = hidden[i].clone()
                        probe.inputs[item] = dict(next_token=ids[i], target_token=target_ids[i],
                                                  target_position=locations[i], row=int(selected[i]))
            scope = (probe.selection.branch("native", prefixes=keys)
                     if probe.selection is not None else nullcontext())
            with scope:
                out = propose(proposer, *args, **kwargs)
            if any(item is not None for item in keys):
                proposals = out.tolist()
                for item, chain in zip(keys, proposals, strict=True):
                    if item is not None:
                        probe.sequences[("native", *item)] = chain
            return out

        GPUModelRunner.propose_draft_token_ids = run_hook
        SpecDecodeBaseProposer.propose = propose_hook


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("capture", "branch", "score"))
    cli.add_argument("--strategy", choices=("B", "F"), required=True)
    cli.add_argument("--target", choices=("fp", "lq"), required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--allowlist", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=base.BASE)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--steps", type=int, default=64)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--foreign-h", type=Path)
    cli.add_argument("--common-positions", type=Path)
    args = cli.parse_args()
    assert (args.phase == "score") == (args.plan is not None)
    assert (args.phase == "branch") == (args.foreign_h is not None)
    base.configure(args.target)

    import torch
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    allow = {key(row): row["prefix_sha256"] for row in rows(args.allowlist)}
    args.draft_tape = None
    trace = base.Trace(args)
    plan = {}
    if args.plan:
        plan = {key(row): row for row in rows(args.plan)}
        assert all(k in allow and v["prefix_sha256"] == allow[k] for k, v in plan.items())
        trace.foreign = plan
        args.draft_tape = args.plan

    def resolve(runner, next_ids, positions):
        requests = list(runner.input_batch.req_ids)
        assert len(requests) == len(next_ids) == len(positions)
        live = ~runner.discard_request_mask.np[:len(requests)]
        result = []
        for req, next_id, pos, valid in zip(requests, next_ids, positions, live, strict=True):
            case = trace.canonical(req)
            count = trace.committed[case] + 1
            item = case, count
            if valid and item in allow:
                assert next_id == trace.reference[case][count - 1], (item, next_id)
                assert pos == 32768 + count - 2, (item, pos)
                result.append(item)
            else:
                result.append(None)
        return result

    original_sample = GPUModelRunner._sample
    original_step = LLMEngine.step
    original_draft = Scheduler.update_draft_token_ids

    def schedule_draft(scheduler, output):
        return original_draft(scheduler, trace.choose_drafts(scheduler, output))

    def sample(runner, logits, meta):
        saved = logits.clone() if meta is not None else logits
        return trace.observe_sample(runner, saved, meta, original_sample(runner, logits, meta))

    def step(engine, *pos, **kwargs):
        return trace.observe_commits(original_step(engine, *pos, **kwargs))

    GPUModelRunner._sample = sample
    Scheduler.update_draft_token_ids = schedule_draft
    LLMEngine.step = step

    selection = None
    probe = None
    if args.strategy == "F" and args.phase != "score":
        from selection_probe import SelectionProbe, load_reference

        selection = SelectionProbe(trace.canonical, reference=(
            load_reference(args.common_positions) if args.common_positions else None))
        selection.install()
    if args.phase == "capture":
        probe = NativeInputs(resolve, selection)
        probe.install()
    elif args.phase == "branch":
        from branch import BranchProbe

        vectors = torch.load(args.foreign_h, map_location="cpu", weights_only=True)
        tape = {key(entry): dict(h=vectors[key(entry)], position=entry["target_position"],
                                 target_token=entry["target_token"], next_token=entry["next_token"])
                for entry in rows(args.foreign_h.with_name("proposer-inputs.jsonl"))}
        assert len(tape) == len(vectors) == len(allow)
        probe = BranchProbe(resolve, reference=tape, selection=selection,
                            common=args.common_positions is not None)
        probe.install()

    original_steps = base.six_case.measure.STEPS
    base.six_case.measure.STEPS = args.steps
    args.precision, args.repeat = args.target, 0
    args.check = args.strategy == "F" or args.phase != "branch"
    try:
        base.six_case.run(args)
    finally:
        base.six_case.measure.STEPS = original_steps
        GPUModelRunner._sample = original_sample
        Scheduler.update_draft_token_ids = original_draft
        LLMEngine.step = original_step

    timing = base.read(args.out / "timing.json")
    assert timing["active_rows"] == [[args.batch, args.batch * 4, args.steps]]
    assert timing["preemptions"] == 0 and timing["per_round"] == [args.batch] * args.steps
    measured = {key(row): row for row in trace.rows if key(row) in allow}
    assert set(measured) == (set(plan) if args.phase == "score" else set(allow)), (
        len(measured), len(allow), args.phase)
    for k, row in measured.items():
        assert row["prefix_sha256"] == allow[k]
        row["strategy"] = args.strategy
        if args.phase == "score":
            requested = plan[k]
            assert row["proposed"] == requested["proposed"]
            for name in ("h", "history", "position_policy", "positions_sha256", "last_refresh", "refresh_source"):
                if name in requested:
                    row[name] = requested[name]
            if "audit_expected" in requested:
                assert row["accepted"] == requested["audit_expected"], (k, row, requested)
                row["audit_expected"] = requested["audit_expected"]
        else:
            row.update(h=args.target, history=args.target, position_policy="native")
        row["verification"] = "direct"
    write_rows(args.out / "acceptance.jsonl", measured.values())
    if probe is not None:
        assert set(probe.hidden) == set(allow), (len(probe.hidden), len(allow))
        torch.save(probe.hidden, args.out / "hidden.pt")
        proposals = []
        for (label, case, p), seq in probe.sequences.items():
            if (case,p) not in allow:
                continue
            if label == "native":
                assert seq == measured[case,p]["proposed"], (case,p,seq)
            proposals.append(dict(strategy=args.strategy, history=args.target, h=(
                base.opposite(args.target) if label.endswith("swap") else args.target),
                position_policy="common" if label.startswith("common") else "native",
                request_id=case, generated_tokens=p, prefix_tokens=32768+p,
                prefix_sha256=allow[case,p], proposed=seq))
        write_rows(args.out / "proposals.jsonl", proposals)
        evidence = getattr(probe, "inputs", None)
        if isinstance(evidence, dict):
            write_rows(args.out / "proposer-inputs.jsonl",
                       (dict(request_id=case, generated_tokens=p, **entry)
                        for (case,p), entry in evidence.items()))
    if selection is not None:
        selection.save(args.out / "selection.json")
    base.write(args.out / "capture-proof.json", dict(
        phase=args.phase, graph_replays=timing["graph_replays_per_round"], matched=len(measured),
        own_hidden=len(probe.hidden) if probe is not None else None,
        direct_audits=sum("audit_expected" in row for row in measured.values()),
        transactions=probe.proof() if hasattr(probe, "proof") else None,
        recorded_fallback_on_unlisted_prefixes=len(trace.missing_foreign),
        reference_sha256=base.sha256(args.reference.read_bytes()).hexdigest(),
        allowlist_sha256=base.sha256(args.allowlist.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
