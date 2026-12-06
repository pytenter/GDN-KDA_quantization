"""Export verified GDN scores and execution metadata without private inputs or outputs."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys


METHODS = "ABD"
SCORER_SHA = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD_SHA = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_source(root, sha_list):
    expected = {}
    for line in sha_list.read_text().splitlines():
        sha, name = line.split()
        assert digest(root / name) == sha,name
        expected[name] = sha
    return expected


def public_worker(worker):
    m = read(worker / "manifest.json")
    p = read(worker / "physical.json")
    assert m["scope"] == "formal" and (worker / "exit.code").read_text().strip() == "0"
    assert p["graph"] and p["window"] == 16 and p["basis"] == "native" and p["leapquant_rank"] == 4
    assert len(p["layers"]) == 24 and not p["dense_state"]
    fields = dict(codes="torch.int8", sk="torch.float32", sv="torch.float32", u="torch.float16", q="torch.float16")
    for layer in p["layers"].values():
        assert {name:layer[name]["dtype"] for name in fields} == fields
    argv = m["argv"][:]
    for arg, label in {
        "--model-path": "<QWEN_3_5_9B_CHECKPOINT>",
        "--speculative-draft-model-path": "<QWEN_3_5_9B_CHECKPOINT>",
        "--host": "<LOOPBACK_HOST>",
        "--port": "<LOCAL_PORT>",
    }.items():
        if arg in argv:
            argv[argv.index(arg) + 1] = label
    stages = 0 if m["method"] == "A" else 4
    assert p["speculative_stage_slots"] == stages
    info = {key:m[key] for key in ("method", "started", "jobs", "torch", "sglang", "cuda")}
    return dict(**info,argv=argv,formal_manifest_sha256=digest(worker/"manifest.json"),
                physical_receipt_sha256=digest(worker/"physical.json"),cuda_graph=True,
                leapquant_rank=4,window=16,stored_dtypes=fields,recurrent_layers=len(p["layers"]),
                speculative_stage_slots=stages)


def run(args):
    root = args.run.resolve()
    plan_path = root / "plan.json"
    plan = read(plan_path)
    final_path = root / "summary.json"
    final = read(final_path)
    assert final["phase"] == "complete" and final["plan_sha256"] == digest(plan_path)
    source = check_source(root,root/"SOURCE_SHA256SUMS")
    backend = check_source(args.backend,root/"BACKEND_SHA256SUMS")
    commit = subprocess.check_output(["git","-C",str(args.sglang),"rev-parse","HEAD"],text=True).strip()
    assert sys.byteorder == "little" and array("q").itemsize == 8
    rows, pairs, owners, workers, gates = [], [], [], {}, []
    for slot, spec in sorted(plan["slots"].items()):
        base = root / "owners" / f"gpu{slot}"
        owner = Path((base / "current").read_text().strip())
        assert (base/"exit.code").read_text().strip() == (owner/"exit.code").read_text().strip() == "0"
        owners.append(dict(gpu_slot=int(slot),scored_requests=90,exit_code=0,
                           finished_utc=(owner/"finished.utc").read_text().strip()))
        for arm in METHODS:
            gate = owner / f"gate-{arm}"
            qual = read(gate / "qualified.json")
            assert qual["method"] == arm and qual["passed"] and qual["real_cuda_graph"]
            evidence = dict(gpu_slot=int(slot),method=arm,qualification_sha256=digest(gate/"qualified.json"),
                            cuda_graph=True,seeds=qual["seeds"])
            if arm != "A":
                branch = read(gate / "prefix-branches.json")
                attn = read(gate / "target-attention.json")
                assert branch["next_outputs_and_all_packed_fields_exact"] and branch["accepted_input_lengths"] == [1,2,3,4]
                evidence.update(accepted_prefix_lengths=branch["accepted_input_lengths"],
                    exact_w16_commit_and_next_output=True,
                    verify_attention=attn["path"],verify_attention_max_relative_l2=max(
                        error for layers in attn["same_kv_attention_l2_by_layer_and_row"].values() for error in layers))
            if arm == "D":
                evidence["refresh_events_checked"] = qual["rift_refresh_files"]
            gates.append(evidence)

        for block in spec["blocks"]:
            for question,seed in block["units"]:
                choices={}
                for arm in METHODS:
                    unit = root / "endpoints" / "formal" / question / str(seed) / arm
                    rp,sp,vp = (unit/f"{name}.json" for name in ("result","score","validated"))
                    r,score,seal = map(read,(rp,sp,vp))
                    assert r["plan_sha256"] == final["plan_sha256"] and r["protocol_sha256"] == plan["protocol_sha256"]
                    assert r["gpu"] == spec["gpu"]
                    assert (r["question"],r["seed"],r["method"]) == (score["question_id"],score["seed"],score["method"]) == (question,seed,arm)
                    assert score["scorer_sha256"] == SCORER_SHA and score["gold_sha256"] == GOLD_SHA
                    assert score["result_sha256"] == seal["sha256"] == digest(rp)
                    ids = r["output_ids"]
                    out_sha = sha256(array("q",ids).tobytes()).hexdigest()
                    assert out_sha == r["token_sha256_int64le"] and score["tokens"] == len(ids)
                    assert score["finish"] == r["end"] and r["cap"] == plan["output_cap"]
                    assert r["stop_ids"] == plan["stops"] and not any(t in plan["stops"] for t in ids[:-1])
                    assert (r["end"]=="eos" and ids[-1] in plan["stops"]) or (r["end"]=="length" and len(ids)==r["cap"])
                    assert type(score["correct"]) is bool and type(score["abstained"]) is bool
                    assert r["sampling_params"]["sampling_seed"] == seed
                    worker = Path(r["worker"])
                    if worker not in workers:
                        workers[worker] = dict(gpu_slot=int(slot),block=worker.name.split("-")[0],**public_worker(worker))
                    assert workers[worker]["gpu_slot"] == int(slot) and workers[worker]["method"] == arm
                    archived = final["rows"][f"{question}/{seed}"][arm]
                    assert archived["correct"] == score["correct"] and archived["sha_score"] == digest(sp)
                    meta = r["engine_meta"]
                    assert bool(meta.get("spec_verify_ct",0)) == (arm != "A")
                    row = dict(problem_id=question,seed=seed,method=arm,gpu_slot=int(slot),
                        correct=score["correct"],abstained=score["abstained"],finish=r["end"],
                        prompt_tokens=r["prompt_count"],output_tokens=len(ids),output_cap=r["cap"],
                        prompt_sha256=r["prompt_sha256_int64le"],output_sha256=out_sha,
                        result_sha256=score["result_sha256"],score_sha256=digest(sp),
                        first_seconds=r["first_seconds"],first_tokens=r["first_tokens"],elapsed_seconds=r["elapsed_seconds"],
                        verification_rounds=int(meta.get("spec_verify_ct") or 0))
                    rows.append(row)
                    choices[arm]=(row,ids,r["sampling_params"])
                assert len({v[0]["prompt_sha256"] for v in choices.values()})==1
                assert choices["A"][2] == choices["B"][2] == choices["D"][2]
                for a,b in ("AB","AD","BD"):
                    x,y=choices[a],choices[b]
                    prefix=next((i for i,(t,u) in enumerate(zip(x[1],y[1])) if t!=u),min(len(x[1]),len(y[1])))
                    pairs.append(dict(problem_id=question,seed=seed,gpu_slot=int(slot),
                        left=a,right=b,same_output=x[1]==y[1],common_prefix_tokens=prefix,
                        left_correct=x[0]["correct"],right_correct=y[0]["correct"]))
    assert len(rows) == len(pairs) == 180 and len(workers) == 18
    for arm in METHODS:
        assert final["arms"][arm]["correct"] == sum(r["correct"] for r in rows if r["method"] == arm)
    for a,b in ("AB","AD","BD"):
        subset = [r for r in pairs if (r["left"],r["right"])==(a,b)]
        for field, wins in (("gained",lambda x,y:not x and y),("lost",lambda x,y:x and not y)):
            assert set(final["pairs"][f"{a}_{b}"][field]) == {
                f"{r['problem_id']}/{r['seed']}" for r in subset if wins(r["left_correct"],r["right_correct"])}
    protocol=read(root.parents[1]/"run/gdn/endpoint_protocol.json")
    assert digest(root.parents[1]/"run/gdn/endpoint_protocol.json") == plan["protocol_sha256"]
    knobs={n:protocol["sampler"][n] for n in ("temperature","top_k","top_p","presence_penalty")}
    metadata=dict(model=plan["model"],benchmark="AIME26 Canonical30 × seeds 1 and 2",
        devices=[dict(gpu_slot=i,model="NVIDIA GeForce RTX 4090") for i in (0,1)],planned=180,scored=180,
        finished_utc=final["finished_utc"],owner_receipts=owners,protocol_sha256=plan["protocol_sha256"],
        plan_sha256=digest(plan_path),final_summary_sha256=digest(final_path),scorer_sha256=SCORER_SHA,gold_sha256=GOLD_SHA,
        max_new_tokens=plan["output_cap"],context_tokens=82432,stop_ids=plan["stops"],sampler=knobs,
        methods={arm:plan[arm] for arm in METHODS},gates=gates,workers=list(workers.values()),
        source_sha256=source,shared_backend_sha256=backend,sglang_git_commit=commit)
    print(json.dumps(dict(manifest=metadata,rows=rows,pairs=pairs),ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("backend",type=Path)
    parser.add_argument("sglang",type=Path)
    run(parser.parse_args())
