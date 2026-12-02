"""Use the admitted per-device CUDA Graph backend for explicitly assigned question/seed pairs."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
from canon_panel import graph_dir, pairs, panel, parent, read, sha, workspace


def run(action, slot, numbers=()):
    prior, root = parent(slot), workspace(slot)
    assert Path.cwd() == prior
    plan, protocol = panel(slot)
    assert read(root / "installed.json")["plan"] == sha(root / "assignment.json")
    sys.path[:0] = [str(prior), str(graph_dir(slot))]
    import generate
    assert Path(generate.__file__).resolve() == prior / "generate.py"
    todo = pairs(plan, slot)
    if action == "generate":
        n, seed = map(int, numbers)
        assert (n, seed) in todo
        todo = [(n, seed)]
    jobs = []
    for n, seed in todo:
        rows = list(generate.define_jobs("kda", protocol, "formal", plan["methods"], [n], [seed]))
        assert [(r["ordinal"], s, m) for r, m, s in rows] == [(n, seed, m) for m in plan["methods"]]
        jobs.extend(rows)
    if action == "preflight":
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        from transformers import AutoTokenizer
        from study import KMODEL
        tok = AutoTokenizer.from_pretrained(str(KMODEL), local_files_only=True, trust_remote_code=True)
        assert all(tok.encode(r["prompt"], add_special_tokens=False) == r["ids"] for r in protocol["cases"].values())
        print(slot, len(jobs), "genuine runner jobs; both seeds, 30 prompts verified; GPU hidden")
        return
    assert action == "generate"
    import graph_run
    import ling_bench
    assert Path(graph_run.__file__).resolve() == graph_dir(slot) / "graph_run.py"
    assert ling_bench.generate_verified is generate.generate_verified
    runtime_identity = graph_run.backend()
    admitted = plan["devices"][slot]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == admitted["uuid"]
    assert runtime_identity["backend_id"] == admitted["backend_id"]
    qualification = prior / "run/kda_cuda_graph/qualification"
    cert = read(qualification / "qualified.json")
    assert sha(qualification / "qualified.json") == admitted["qualification_sha256"]
    assert cert["protocol_sha256"] == plan["original_protocol_sha256"]
    for name in ("runtime", "replay", "speed"):
        assert sha(qualification / (name + ".json")) == cert[name + "_sha256"]
    assert cert["parent_replay_sha256"] == sha(prior / "run/kda_fused/qualification/token_replay.json")
    smoke = read(qualification / "smoke.json")
    assert set(smoke) == set(plan["methods"]) and sha(qualification / "smoke.json") == admitted["smoke_sha256"]
    for label, evidence in smoke.items():
        assert evidence["result_sha256"] == sha(prior / "run/kda_cuda_graph/endpoints/smoke/aime26_11/1" / label / "result.json")
    def attach(wrapper, tokenizer, model, fit, runtime):
        assert runtime == read(qualification / "runtime.json")
        assert all(tokenizer.encode(r["prompt"], add_special_tokens=False) == r["ids"] for r, _, _ in jobs)
        model.graph_wrapper = wrapper
    # generate_verified resolves both the trial protocol and CPU scorer through its
    # own module's ROOT. All model, graph, mask and sampler modules keep the original root.
    assert generate.ROOT == graph_run.ROOT == ling_bench.ROOT == prior
    with patch.object(generate, "ROOT", root), graph_run.delayed_graph_startup():
        graph_run.ling("formal", jobs, bank_type=graph_run.GraphBank, prepare=attach,
                       metadata=runtime_identity, output_base=root / "run/kda")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3:])

