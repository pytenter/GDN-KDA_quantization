"""Read the GDN handover and verify a real graph-scored example when available."""
import hashlib
import json
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(root):
    base = root/"run/gdn_sglang"
    graph = root/"run/gdn_cuda_graph"
    handover = graph/"handover"
    qualification = graph/"qualification"
    formal = base/"endpoints/formal"
    protocol = read(base/"endpoint_protocol.json")
    methods = protocol["formal_methods"]
    result = {"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), "protocol_sha256":sha(base/"endpoint_protocol.json")}
    for tag in ("draining","acquired","worker","qualified","finished"):
        receipt = handover/(tag+".json")
        if receipt.is_file():
            result[tag] = read(receipt)
    if "qualified" in result:
        cert = read(qualification/"qualified.json")
        assert sha(qualification/"qualified.json")==result["qualified"]["admission"]
        assert sha(qualification/"smoke.json")==result["qualified"]["smoke"]
        for name in ("runtime","replay","speed"):
            assert cert[name+"_sha256"]==sha(qualification/(name+".json"))
        assert cert["protocol_sha256"]==result["protocol_sha256"] and cert["methods"]==methods
        assert cert["parent_backend_id"]==read(base/"qualification/qualified.json")["backend_id"]
        replay = read(qualification/"replay.json")
        assert all(row["exact"] and len(row["positions"])==row["steps"]+1 for row in replay.values())
        for row in replay.values():
            for step in (0,1,16,row["steps"]):
                assert len(row["positions"][step]["state"])==cert["layers"]
        smoke = read(qualification/"smoke.json")
        assert set(smoke)==set(methods)
        result["verification"] = dict(gpu=cert["gpu"],backend_id=cert["backend_id"],methods=methods,layers=cert["layers"],
            fixed_trajectories=len(replay),logit_comparisons=sum(len(row["positions"]) for row in replay.values()),
            smoke_configurations=len(smoke))
        speed = read(qualification/"speed.json")
        result["paired_decode_tps"] = {name:{"eager":r["eager"]["tokens_per_second"],"graph":r["graph"]["tokens_per_second"],
                                                "speedup":r["speedup"]} for name,r in speed.items()}
    completed, graph_results, active = 0, [], []
    failures = {read(p)["unit"] for p in (base/"continuation_20261129/failures").glob("*.json")}
    for start in sorted(formal.glob("*/*/*/start.json")):
        unit = start.parent
        record = read(start)
        name = unit.relative_to(formal).as_posix()
        graph_run = record["runtime"].get("graph_mode") == "SGLang full decode CUDA Graph"
        if (unit/"score.json").is_file() and (unit/"validated.json").is_file():
            completed += 1
            if graph_run:
                assert record["runtime"]["backend_id"]==result["verification"]["backend_id"]
                graph_results.append((record["start_utc"],unit))
        elif name not in failures:
            progress = unit/"progress.json"
            active.append(dict(unit=name,graph=graph_run,**(read(progress) if progress.is_file() else {})))
    result.update(total_closed_and_scored=completed,graph_closed_and_scored=len(graph_results),active=active,
                  retained_numeric_failures=len(failures))
    if graph_results:
        _,unit = min(graph_results)
        seal,score = read(unit/"validated.json"),read(unit/"score.json")
        assert sha(unit/"result.json")==seal["sha256"]==score["result_sha256"]
        data = read(unit/"result.json")
        result["first_formal_graph"] = dict(unit=unit.relative_to(formal).as_posix(),tokens=seal["token_count"],end=data["end"],
            seconds=data["elapsed_seconds"],tokens_per_second=seal["token_count"]/data["elapsed_seconds"],result_sha256=seal["sha256"])
    return result


if __name__=="__main__":
    print(json.dumps(observe(Path.cwd()),sort_keys=True,indent=2))
