"""Validate a device's graph-vs-eager proof before accepting its new worker identity."""
import json
from pathlib import Path
from deployment import read, sha, PROTOCOL


def certify(path, parent, expected_methods, eager_path):
    original = read(eager_path/"token_replay.json")
    before = original["runtime"]
    cert = read(path/"qualified.json")
    rt = read(path/"runtime.json")
    assert cert["parent_backend_id"] == rt["parent_backend_id"] == before["backend_id"] == parent["backend_id"]
    assert cert["backend_id"] == rt["backend_id"] and rt["backend_id"].startswith("ling-kda-cuda-graph-")
    assert cert["uuid"] == rt["gpu"] == parent["uuid"] and cert["protocol_sha256"] == PROTOCOL
    assert cert["methods"] == expected_methods and cert["layers"] == 18 and rt["graph_batch_size"] == 1
    assert cert["parent_replay_sha256"] == sha(eager_path/"token_replay.json")
    for key in ("runtime", "replay", "speed"):
        assert cert[key+"_sha256"] == sha(path/(key+".json"))
    for key in set(before) - {"backend_id", "decode_backend", "common_server_args"}:
        assert before[key] == rt[key], key
    flags = list(rt["common_server_args"])
    pos = flags.index("--cuda-graph-config")
    assert json.loads(flags[pos+1]) == {"decode":{"backend":"full","bs":[1],"max_bs":1},"prefill":{"backend":"disabled"}}
    flags[pos:pos+2] = ["--disable-cuda-graph"]
    assert flags == before["common_server_args"]
    for filename in ("graph_run.py","runtime.py"):
        assert rt["graph_sources"][filename] == sha(Path(__file__).resolve().parent/"kda_cuda_graph"/filename)
    replay = read(path/"replay.json")
    assert replay.keys() == original["rows"].keys()
    for key, result in replay.items():
        baseline = original["rows"][key]
        assert result["graph"] == baseline["fused"] and result["input_ids_sha256"] == baseline["input_ids_sha256"]
        assert result["gpu_writes_verified_per_layer"] == result["steps"] == baseline["steps"] and result["exact_eager"]
    smoke = read(path/"smoke.json")
    previous = read(eager_path/"free_smoke.json")["methods"]
    assert set(smoke) == set(expected_methods) == set(previous)
    for label, item in smoke.items():
        assert item["eager_sha256"] == previous[label]["fused"] and item["token_sha256"] == previous[label]["token_sha256"]
        assert item["tokens"] == previous[label]["tokens"] and item["end"] == previous[label]["end"]
    speeds = read(path/"speed.json")
    assert {f"96/{m}" for m in expected_methods} | {"4096/H_row_r_16","4096/DAMP16"} == set(speeds)
    for row in speeds.values():
        a,b = row["runs"]["eager"], row["runs"]["graph"]
        assert a["steps"] == b["steps"] == 48 and a["final_logits"] == b["final_logits"] and a["sampled"] == b["sampled"]
        assert row["speedup"] == b["tokens_per_second"] / a["tokens_per_second"]
    return dict(uuid=rt["gpu"], backend_id=rt["backend_id"], runtime=rt,
                admission=sha(path/"qualified.json"), smoke=sha(path/"smoke.json"))
