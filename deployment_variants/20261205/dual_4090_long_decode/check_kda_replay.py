"""Qualify the fixed work and record residual differences for a speed comparison."""
from pathlib import Path
import json

import numpy as np


def rows(folder, name):
    return np.load(Path(folder)/(name+".npz"),allow_pickle=False)


ordinary = rows("kda-ordinary-replay-repeat","ordinary-logits")
repeat = rows("kda-ordinary-replay","ordinary-logits")
assert Path("kda-ordinary-replay-repeat/exit.code").read_text().strip()=="0"
assert np.array_equal(ordinary["logits"],repeat["logits"])
reference = rows("kda-native-reference","first-verify")
results = {}

for label, sample in (
    ("serial_extend",reference),
    ("full",rows("kda-full-check","first-verify")),
    ("rift",rows("kda-rift-check","first-verify")),
):
    assert np.array_equal(sample["input_ids"],ordinary["input_ids"])
    assert np.array_equal(sample["positions"],ordinary["positions"])
    expected,actual=(x["logits"].astype(np.float64) for x in (ordinary,sample))
    assert actual.shape==expected.shape and actual.shape[0]==4
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    assert np.array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
    relative = np.linalg.norm(actual-expected,axis=1)/np.linalg.norm(expected,axis=1)
    results[label]=dict(logits_l2_vs_ordinary=relative.tolist(),top1_matches_all_four=True,
                        elementwise_logits_match=bool(np.array_equal(actual,expected)))
    if label in ("full","rift"):
        path=Path(f"kda-{label}-check")
        assert (path/"exit.code").read_text().strip()=="0"
        attention=json.loads((path/"target-attention.json").read_bytes())
        assert attention["path"]=="four causal split-KV decode rows"
        assert attention["cuda_graph"] and not attention["deterministic"]
        assert all(0 <= x < .007 for row in attention["same_kv_attention_l2_by_layer_and_row"].values() for x in row)
        branches=json.loads((path/"prefix-branches.json").read_bytes())
        assert branches["accepted_input_lengths"]==[1,2,3,4]
        assert branches["next_outputs_and_all_packed_fields_exact"]
        results[label]["attention"]=attention
        results[label]["w16_four_prefixes_exact"]=True
assert (Path("kda-rift-check")/"read-decode1-long.json").is_file()
record=dict(model="kda",scope="speed qualification with non-deterministic server setting",
            candidate_ids=ordinary["input_ids"].tolist(),positions=ordinary["positions"].tolist(),
            second_ordinary_replay_exact=True,routes=results)
out=Path("kda-split-verifier-gate.json")
with out.open("x") as stream:
    json.dump(record,stream,indent=2,allow_nan=False)
    stream.write("\n")
