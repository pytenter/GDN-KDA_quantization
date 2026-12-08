"""Run the historical FP, C128 I8 and DAMP16 with the original sampler and graph."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import sys
import types
from unittest.mock import patch

from table1_common import (CONTEXT, ROOT, STUDY, checked_device, digest, frozen_inputs, jobs_for, read,
                    save, tokens_hash, unit_path, utc, verify_unit)


def main():
    parser = ArgumentParser()
    parser.add_argument("slot", type=int, choices=(0, 1))
    parser.add_argument("mode", choices=("FP", "I8", "DAMP16"))
    parser.add_argument("phase", choices=("gate", "formal"))
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    slot, mode, evidence = args.slot, args.mode, args.evidence
    gpu = checked_device(slot)
    protocol = frozen_inputs()
    jobs = {tuple(row) for row in jobs_for(slot, mode)}
    assert jobs
    evidence.mkdir(exist_ok=True)
    sys.path[:0] = [str(STUDY / "gdn_cuda_graph"), str(STUDY)]
    import gdn_graph as graph
    import torch
    from plans import methods
    from study import panel

    origin = STUDY / "gdn_cuda_graph/gdn_sglang_graph.py"
    frozen = read(ROOT / "dependencies.json")
    assert digest(origin) == frozen[str(origin)]
    text = origin.read_text()
    guard = 'assert torch.cuda.device_count()==1 and "283734e9" in str(torch.cuda.get_device_properties(0).uuid)'
    replacement = ('assert torch.cuda.device_count() == 1 and '
                   '("GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")) == __checked_gpu')
    assert text.count(guard) == 1
    entry = types.ModuleType("table1_ordinary_entry")
    entry.__file__ = str(origin)
    entry.__dict__["__checked_gpu"] = gpu
    exec(compile(text.replace(guard, replacement), str(origin), "exec"), entry.__dict__)

    original_arguments = entry.arguments
    original_generate = entry.generate_verified

    def arguments(inputs):
        flags = original_arguments(inputs)
        for opt, value in (("--port", 34280 + slot), ("--context-length", CONTEXT), ("--max-total-tokens", CONTEXT)):
            flags[flags.index(opt) + 1] = str(value)
        return flags

    def qualify(wrapper, tokenizer, model, fit, runtime):
        assert runtime["gpu"] == gpu and runtime["actual_max_tokens"] >= CONTEXT
        assert runtime["graph_batch_size"] == 1 and len(model.layers) == 24
        doc = next(d for d in panel() if d["role"] == "holdout")
        ids = tokenizer(doc["text"], add_special_tokens=False).input_ids[:160]
        assert len(ids) == 160
        config = methods("gdn")[mode]
        eager = graph.fixed(wrapper, tokenizer, model, fit, config, graph.eager.RequestBank, ids, 96, 64, 3, timing=False)
        captured = graph.fixed(wrapper, tokenizer, model, fit, config, graph.GraphBank, ids, 96, 64, 3, timing=False)
        if eager != captured:
            first = next(i for i, (x, y) in enumerate(zip(eager, captured)) if x != y)
            save(evidence / "first-difference.json", dict(position=first, eager=eager[first], graph=captured[first]))
            raise ValueError(f"Fixed-token CUDA Graph parity failed: {mode}, position {first}")
        save(evidence / "runtime.json", runtime)
        save(evidence / "qualified.json", dict(mode=mode, slot=slot, gpu=gpu, input_sha=tokens_hash(ids),
             steps=64, seed=3, exact_graph_eager_logits_state_and_sample=True, layers=model.layers,
             codec=dict(vars(config)), runtime_sha256=digest(evidence / "runtime.json")))

    def admitted(runtime, action):
        assert action == "formal"
        gate = Path((evidence.parent.parent / "gate" / "admitted").read_text().strip())
        qual = read(gate / "qualified.json")
        assert qual["gpu"] == gpu and qual["mode"] == mode and qual["exact_graph_eager_logits_state_and_sample"]
        compare = gate / "runtime.json"
        assert qual["runtime_sha256"] == digest(compare) and runtime == read(compare)

    def generation(kind, scope, tasks, runtime, produce, output_base):
        assert kind == "gdn" and scope == "formal" and output_base == ROOT
        selected = [(case, m, seed) for case, m, seed in tasks if m == mode and (case["id"], seed) in jobs]
        assert {(case["id"], seed) for case, _, seed in selected} == jobs
        for case, m, seed in selected:
            path = unit_path(m, case["id"], seed)
            if not (path / "result.json").is_file():
                if (path / "start.json").is_file():
                    save(evidence / f"retry-{case['id']}-{seed}.json",
                         dict(previous_start_sha256=digest(path / "start.json"), resumed=utc()))
                save(evidence / "current.json", dict(mode=m, question=case["id"], seed=seed, started=utc()))
                original_generate(kind, scope, [(case, m, seed)], runtime, produce, output_base=output_base)
            verify_unit(path, case, m, seed, close=True)
            (evidence / "current.json").unlink(missing_ok=True)
            print("verified", m, case["id"], seed, flush=True)

    with ExitStack() as patches, torch.inference_mode():
        for obj, key, value in (
                (entry, "arguments", arguments), (entry, "generate_verified", generation),
                (graph, "qualify", qualify), (graph, "admitted", admitted),
                (graph, "output_base", lambda _action, _protocol: ROOT)):
            patches.enter_context(patch.object(obj, key, value))
        if args.phase == "gate":
            entry.main("qualify")
        else:
            entry.main("formal", [mode], sorted({int(q[-2:]) for q, _ in jobs}), sorted({s for _, s in jobs}))
    save(evidence / "complete.json", dict(mode=mode, slot=slot, gpu=gpu, phase=args.phase,
                                         jobs=len(jobs) if args.phase == "formal" else 0))


if __name__ == "__main__":
    main()
