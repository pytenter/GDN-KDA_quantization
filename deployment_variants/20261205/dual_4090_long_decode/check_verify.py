"""Check both rerun arms against the same target inputs on the prior verifier."""
import json
from pathlib import Path
import sys

import numpy as np


model=sys.argv[1]
reference_path=Path(f"{model}-native-reference")
assert (reference_path/"exit.code").read_text().strip()=="0"
reference=np.load(reference_path/"first-verify.npz",allow_pickle=False)
routes={}
for arm in ("full","rift"):
    run=Path(f"{model}-{arm}-check")
    assert (run/"exit.code").read_text().strip()=="0"
    actual=np.load(run/"first-verify.npz",allow_pickle=False)
    assert np.array_equal(actual["input_ids"],reference["input_ids"])
    assert np.array_equal(actual["positions"],reference["positions"])
    assert actual["logits"].shape==reference["logits"].shape and actual["logits"].shape[0]==4
    expected=reference["logits"]
    received=actual["logits"]
    relative=np.linalg.norm(received-expected,axis=1)/np.linalg.norm(expected,axis=1).clip(min=1.e-8)
    assert np.isfinite(relative).all() and relative.max()<.015, relative
    route=json.loads((run/"target-attention.json").read_bytes())
    assert route["path"]=="four causal split-KV decode rows" and route["cuda_graph"] and not route["deterministic"]
    assert json.loads((run/"prefix-branches.json").read_bytes())["next_outputs_and_all_packed_fields_exact"]
    routes[arm]=dict(logits_relative_l2=relative.tolist(),
                     same_top1=(received.argmax(axis=1)==expected.argmax(axis=1)).tolist(),
                     attention=route)
out=Path(f"{model}-split-verifier-gate.json")
out.write_text(json.dumps(dict(check="passed",model=model,seed=1,verify_inputs_identical=True,
                               positions=reference["positions"].tolist(),routes=routes),indent=2)+"\n")
