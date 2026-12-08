"""Bind both correctness gates to the exact adapter and shared kernels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    args = parser.parse_args()
    root = args.qualification
    source = Path(__file__).resolve().parent.parent / "pro6000_vllm_lq"
    kernels = (source / "gdn_verify.py", source / "gdn_shared_verify.py")
    author_path, model_path = (root / name for name in ("author-check.json", "real-model-check.json"))
    author = json.loads(author_path.read_bytes())
    model = json.loads(model_path.read_bytes())
    logits = json.loads((root / "shared-model/raw_target_logits.json").read_bytes())
    assert model["passed"] and model["exact_raw_logits"] and model["exact_accepted_lengths"]
    assert model["exact_committed_tokens"] and model["cuda_graph"]
    assert logits["verifier_sha256"] == digest(kernels[0])
    assert model["shared"]["receipt_sha256"]["raw_target_logits.json"] == digest(
        root / "shared-model/raw_target_logits.json")
    assert all(author["source_sha256"][path.name] == digest(path) for path in kernels)
    assert len(author["trials"]) == 18
    assert all(trial["terminal_committed_state_exact"] and trial["null_slot_preserved"]
               for trial in author["trials"])
    assert sum(trial["graph_replay"] for trial in author["trials"]) == 16
    boundaries = set()
    routed = dict(shared_rows=0, legacy_rows=0)
    for trial in author["trials"]:
        for round_ in trial["rounds"]:
            assert round_["outputs_exact"] and round_["accepted_prefix_counters_exact"]
            boundaries.update(x for x in round_["boundary_position"] if x is not None)
            for event in round_["path_trace"].get("shared", []):
                if event["phase"] == "shared_checkpoint":
                    for key in routed:
                        routed[key] += event[key]
    assert boundaries == {1, 2, 3, 4} and all(routed.values())
    payload = dict(qualified=True, verifier_sha256=digest(kernels[0]),
                   shared_kernel_sha256=digest(kernels[1]),
                   qualification_sha256={path.name: digest(path) for path in (author_path, model_path)},
                   author_trials=len(author["trials"]), eager_rows_by_path=routed,
                   verification_logit_rows=model["shared"]["counts"]["verification_logit_rows"])
    with (root / "admission.json").open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
