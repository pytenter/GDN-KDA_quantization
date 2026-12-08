"""Admit formal timing only after bitwise kernel and real-model qualification."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LQ = HERE.parent / "pro6000_vllm_lq"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    root = parser.parse_args().qualification
    kernel, model = (read(root / name) for name in ("kernel-check.json", "model-check.json"))
    assert kernel["passed"] and model["passed"]
    assert model["exact_raw_logits"] and model["exact_accepted_lengths"] and model["exact_committed_tokens"]
    assert model["cuda_graph"] and model["grouped_split_kv"] == 16 and model["context_tokens"] == 32768
    assert len(kernel["trials"]) == 18 and sum(trial["graph_replay"] for trial in kernel["trials"]) == 16
    boundaries = set()
    for trial in kernel["trials"]:
        assert trial["terminal_committed_state_exact"] and trial["null_slot_preserved"]
        for round_ in trial["rounds"]:
            assert round_["outputs_exact"] and round_["accepted_prefix_counters_exact"]
            boundaries.update(pos for pos in round_["boundary_position"] if pos is not None)
    assert boundaries == {1, 2, 3, 4} and all(kernel["fused_route_evidence"].values())

    paths = [LQ / name for name in ("gdn_verify.py", "gdn_shared_verify.py", "gdn_fused_verify.py")]
    sources = {path.name: digest(path) for path in paths}
    assert all(kernel["source_sha256"][name] == code for name, code in sources.items())
    for arm, flag in (("shared", "0"), ("fused", "1")):
        folder = root / f"{arm}-model"
        bound = read(folder / "implementation.json")
        assert bound["implementation"] == arm and bound["shared_flag"] == "1" and bound["fused_flag"] == flag
        assert model[arm]["counts"]["verified_followups_after_rejection"] > 0
        for name, expected in model[arm]["receipt_sha256"].items():
            assert digest(folder / name) == expected
        if arm == "fused":
            assert sources == bound["sources"]

    payload = dict(
        qualified=True, verifier_sha256=sources["gdn_verify.py"],
        shared_kernel_sha256=sources["gdn_shared_verify.py"],
        fused_kernel_sha256=sources["gdn_fused_verify.py"], author_trials=len(kernel["trials"]),
        verification_logit_rows=model["fused"]["counts"]["verification_logit_rows"],
        fused_route_evidence=kernel["fused_route_evidence"],
        qualification_sha256={name: digest(root / name) for name in ("kernel-check.json", "model-check.json")},
    )
    with (root / "admission.json").open("x") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
