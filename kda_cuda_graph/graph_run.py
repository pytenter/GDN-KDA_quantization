"""Qualify and run full decode graphs in a deployed 176K KDA cohort."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import torch
from endpoint_protocol import FORMAL, content_sha, ints_sha
from generate import definition, define_jobs
from kda_fast_state import FusedBank
from kda_fused_audit import timed, trajectory
from kda_fused_run import admitted, identity
from ling_bench import ling
from plans import methods
from study import ROOT, digest, panel, read, save_json
from runtime import GraphBank, delayed_graph_startup


HERE = Path(__file__).resolve().parent
OUT = ROOT / "run/kda_cuda_graph"


def backend():
    import sglang
    parent = identity()
    admitted(parent)
    paths = {p.name: digest(p) for p in (HERE/"graph_run.py", HERE/"runtime.py")}
    impl = Path(sglang.__file__).parent / "srt/model_executor"
    for name in ("model_runner.py", "model_runner_components/cuda_graph_setup.py",
                 "runner/decode_cuda_graph_runner.py", "runner/eager_runner.py"):
        paths["sglang/"+name] = digest(impl/name)
    stamp = content_sha({"parent": parent["backend_id"], "graph_sources": paths})
    return dict(parent, parent_backend_id=parent["backend_id"], backend_id="ling-kda-cuda-graph-"+stamp,
                graph_sources=paths, decode_backend="SGLang full decode CUDA Graph with request-local physical state",
                graph_batch_size=1, graph_counter="one device increment after each captured KDA state write")


def first_difference(expected, actual):
    for left, right in zip(expected, actual):
        if left != right:
            fields = [key for key in left if left[key] != right.get(key)]
            layers = [i for i, val in left.get("saved_by_layer", {}).items()
                      if right.get("saved_by_layer", {}).get(i) != val]
            return {"step": left["step"], "fields": fields, "layers": layers}
    return {"lengths": [len(expected), len(actual)]}


@torch.inference_mode()
def audit(wrapper, tok, model, fit, runtime):
    model.graph_wrapper = wrapper
    dest = OUT/"qualification"
    baseline = ROOT/"run/kda_fused/qualification/token_replay.json"
    controls = read(baseline)
    assert controls["runtime"]["gpu"] == runtime["gpu"]
    assert controls["runtime"]["backend_id"] == runtime["parent_backend_id"]
    cases = {d["id"]: d for d in panel() if d["role"] == "holdout"}
    plans = methods("kda")
    first = next(iter(cases))
    rows, speeds = {}, {}
    save_json(dest/"runtime.json", runtime)
    for key, reference in sorted(controls["rows"].items(), key=lambda r: (r[0].split("/")[0] != first, r[0])):
        doc, label = key.split("/")
        ids = tok(cases[doc]["text"], add_special_tokens=False).input_ids[:416]
        steps = reference["steps"]
        assert ints_sha(ids[:96+steps]) == reference["input_ids_sha256"]
        fresh = trajectory(wrapper, tok, model, fit, plans[label], GraphBank, ids, steps)
        if fresh != reference["fused"]:
            diff = first_difference(reference["fused"], fresh)
            save_json(dest/"difference.json", dict(key=key, difference=diff, eager=reference["fused"], graph=fresh))
            raise RuntimeError(("fixed inputs differ", key, diff))
        rows[key] = dict(steps=steps, input_ids_sha256=reference["input_ids_sha256"], graph=fresh,
                         exact_eager=True, gpu_writes_verified_per_layer=steps)
        save_json(dest/"replay.json", rows)
        print("graph fixed-input parity", key, steps, flush=True)
    labels = FORMAL["kda"]
    assert set(k.split("/")[1] for k in rows) == set(labels)
    closed = ROOT/"timing_reference_256k"
    assert read(closed/"validated.json")["sha256"] == digest(closed/"result.json")
    long_ids = definition("kda")["cases"]["aime26_11"]["ids"] + read(closed/"result.json")["output_ids"]
    short_ids = tok(cases[first]["text"], add_special_tokens=False).input_ids[:416]
    for prefix, ids, group in ((96, short_ids, labels), (4096, long_ids, ["H_row_r_16", "DAMP16"])):
        for label in group:
            runs = {}
            for name, cls in (("eager", FusedBank), ("graph", GraphBank)):
                runs[name] = timed(wrapper, tok, model, fit, plans[label], cls, ids, prefix, 8, 48)
            a, b = runs["eager"], runs["graph"]
            if (a["final_logits"], a["sampled"]) != (b["final_logits"], b["sampled"]):
                save_json(dest/"timing_difference.json", dict(prefix=prefix, label=label, runs=runs))
                raise RuntimeError(("timed trajectories differ", prefix, label))
            ratio = b["tokens_per_second"] / a["tokens_per_second"]
            speeds[f"{prefix}/{label}"] = dict(runs=runs, speedup=ratio, input_ids_sha256=ints_sha(ids[:prefix+56]))
            print("graph paired speed", prefix, label, a["tokens_per_second"], b["tokens_per_second"], flush=True)
            save_json(dest/"speed.json", speeds)
    save_json(dest/"qualified.json", dict(backend_id=runtime["backend_id"], parent_backend_id=runtime["parent_backend_id"],
              uuid=runtime["gpu"], protocol_sha256=digest(ROOT/"run/kda/endpoint_protocol.json"),
              parent_replay_sha256=digest(baseline), runtime_sha256=digest(dest/"runtime.json"),
              replay_sha256=digest(dest/"replay.json"), speed_sha256=digest(dest/"speed.json"),
              methods=labels, layers=len(model.layers), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


def run(action, questions):
    basert = backend()
    protocol = definition("kda")
    expected = digest(ROOT/"run/kda/endpoint_protocol.json")
    assert protocol["context_length"] == 180224
    if action == "qualify":
        with delayed_graph_startup():
            ling(action, [], bank_type=GraphBank, prepare=audit, metadata=basert)
        return
    dest = OUT/"qualification"
    cert = read(dest/"qualified.json")
    assert cert["protocol_sha256"] == expected and cert["backend_id"] == basert["backend_id"]
    for file in ("runtime", "replay", "speed"):
        assert cert[file+"_sha256"] == digest(dest/(file+".json"))
    assert cert["parent_replay_sha256"] == digest(ROOT/"run/kda_fused/qualification/token_replay.json")
    def attach(wrapper, tok, model, fit, runtime):
        assert runtime == read(dest/"runtime.json")
        model.graph_wrapper = wrapper
    jobs = list(define_jobs("kda", protocol, action, None, questions, [1]))
    if action == "formal":
        if not questions:
            raise ValueError("Pass the questions owned by this device")
        smoke = read(dest/"smoke.json")
        assert set(smoke) == set(FORMAL["kda"])
        for label, row in smoke.items():
            assert row["result_sha256"] == digest(OUT/"endpoints/smoke/aime26_11/1"/label/"result.json")
    else:
        save_json(OUT/"endpoint_protocol.json", protocol)
    with delayed_graph_startup():
        ling(action, jobs, bank_type=GraphBank, prepare=attach, metadata=basert,
             output_base=OUT if action=="smoke" else None)
    if action == "smoke":
        rows = {}
        for row, label, seed in jobs:
            rel = Path("endpoints/smoke")/row["id"]/str(seed)/label
            old, new = ROOT/"run/kda_fused"/rel, OUT/rel
            a,b = read(old/"result.json"), read(new/"result.json")
            assert read(new/"validated.json")["sha256"] == digest(new/"result.json")
            assert read(old/"validated.json")["sha256"] == digest(old/"result.json")
            assert b["runtime"] == read(dest/"runtime.json")
            for k in ("output_ids","token_sha256_int64le","end","seed","cap","writes_per_layer","next_reads_per_layer"):
                assert a[k] == b[k], (label,k)
            rows[label] = dict(result_sha256=digest(new/"result.json"), eager_sha256=digest(old/"result.json"),
                               tokens=len(b["output_ids"]), token_sha256=b["token_sha256_int64le"], end=b["end"])
        save_json(dest/"smoke.json", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("qualify", "smoke", "formal"))
    cli.add_argument("--questions", nargs="+", type=int)
    opt = cli.parse_args()
    run(opt.action, opt.questions)
