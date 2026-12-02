"""Summarize graph admissions, active work and a closed real example from the Ling copy."""
import hashlib
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(experiment):
    control = experiment/"run/kda_rental_20261201"
    cohort = experiment/"cohorts/kda_176k"
    plan = read(control/"assignment.json")
    result = {}
    for name, questions in plan["questions"].items():
        is_origin = name == "origin"
        qual = cohort/"run/kda_cuda_graph/qualification" if is_origin else control/"incoming/graph_qualification"/name
        state = {"assigned": len(questions)*len(plan["methods"]), "graph_closed_and_scored": 0,
                 "total_closed_and_scored": 0}
        result[name] = state
        if (qual/"qualified.json").is_file() and (qual/"smoke.json").is_file():
            cert = read(qual/"qualified.json")
            assert cert["speed_sha256"] == sha(qual/"speed.json") and cert["replay_sha256"] == sha(qual/"replay.json")
            assert cert["runtime_sha256"] == sha(qual/"runtime.json") and cert["protocol_sha256"] == plan["protocol_sha256"]
            if not is_origin:
                ack = control/("graph_"+name+".json")
                assert read(ack)["admission"] == sha(qual/"qualified.json") and read(ack)["smoke"] == sha(qual/"smoke.json")
            paths = read(qual/"replay.json")
            speeds = read(qual/"speed.json")
            state["verification"] = dict(backend_id=cert["backend_id"], gpu=cert["uuid"], methods=cert["methods"],
                layers=cert["layers"], fixed_trajectories=len(paths), logit_comparisons=sum(len(v["graph"]) for v in paths.values()),
                fixed_decode_steps=sum(v["steps"] for v in paths.values()), smoke_configurations=len(read(qual/"smoke.json")),
                qualification_sha256=sha(qual/"qualified.json"), smoke_sha256=sha(qual/"smoke.json"))
            state["paired_decode_tps"] = {key:{"eager":round(row["runs"]["eager"]["tokens_per_second"],3),
                    "graph":round(row["runs"]["graph"]["tokens_per_second"],3),"speedup":round(row["speedup"],3)}
                    for key,row in speeds.items()}
        physical = sorted([cohort/"run/kda/endpoints/formal"/f"aime26_{q:02}"/"1"/m
                          for q in questions for m in plan["methods"]])
        examples = []
        for p in physical:
            if not (p/"start.json").is_file():
                continue
            started = read(p/"start.json")
            is_graph = "ling-kda-cuda-graph-" in started["runtime"]["backend_id"]
            if (p/"score.json").exists() and (p/"validated.json").exists():
                state["total_closed_and_scored"] += 1
                if is_graph:
                    assert state["verification"]["backend_id"] == started["runtime"]["backend_id"]
                    state["graph_closed_and_scored"] += 1
                    examples.append((started["start_utc"],p))
            elif is_origin:
                progress = p/"progress.json"
                state["active"] = dict(unit=p.relative_to(cohort/"run/kda/endpoints/formal").as_posix(),graph=is_graph,
                                       **(read(progress) if progress.exists() else {}))
        if examples:
            _,p = min(examples)
            seal,score = read(p/"validated.json"),read(p/"score.json")
            data = read(p/"result.json")
            assert sha(p/"result.json") == seal["sha256"] == score["result_sha256"]
            if not is_origin:
                assert read(p/"rental_provenance.json")["independent_cpu_score_sha256"] == sha(p/"score.json")
            elapsed = data["elapsed_seconds"]
            state["first_formal_graph"] = dict(question=data["question"],method=data["method"],seed=data["seed"],end=data["end"],
                tokens=seal["token_count"],seconds=elapsed,tokens_per_second=seal["token_count"]/elapsed,
                per_layer_writes=data["writes_per_layer"],per_layer_reads=data["next_reads_per_layer"], result_sha256=seal["sha256"])
        if not is_origin:
            snap = read(control/"incoming/live"/(name+".json"))
            state["shard_observed_utc"] = snap["utc"]
            if snap["active"]:
                assert len(snap["active"]) == 1
                proc = snap["worker"]
                assert proc and proc["gpu"] == snap["device"]
                state["active"] = dict(**snap["active"][0],graph=any(Path(a).name=="graph_run.py" for a in proc["argv"]),
                                       pid=proc["pid"], ticks=proc["ticks"])
    return dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),protocol_sha256=plan["protocol_sha256"],
                assignment_sha256=sha(control/"assignment.json"), shards=result)


if __name__ == "__main__":
    print(json.dumps(observe(Path(sys.argv[1]).resolve()),sort_keys=True,indent=2))
