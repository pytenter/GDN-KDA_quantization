"""Compare both real model paths on each shared candidate prefix."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import torch
from runner import write


def error(reference, value):
    ref = reference.float()
    gap = value.float() - ref
    assert torch.isfinite(gap).all()
    return dict(max_abs=float(gap.abs().max()), relative_l2=float(gap.norm()/ref.norm().clamp_min(1.e-12)),
                elements_different=int((gap!=0).sum()))


def main():
    parser = ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    left_paths = sorted(args.snapshot.glob("round-*.pt"))
    right_paths = sorted(args.replay.glob("round-*.pt"))
    shared = []
    for old, new in zip(left_paths, right_paths):
        a = torch.load(old, weights_only=True)
        b = torch.load(new, weights_only=True)
        assert a["round"] == b["round"] and a["candidate_ids"] == b["candidate_ids"]
        assert a["positions"] == b["positions"] and a["prior_output_tokens"] == b["prior_output_tokens"]
        old_argmax = a["logits"].argmax(dim=-1)
        new_argmax = b["logits"].argmax(dim=-1)
        shared.append(dict(round=a["round"], positions=a["positions"], candidates=a["candidate_ids"],
                           snapshot_committed=a["accepted"], replay_committed=b["accepted"],
                           snapshot_argmax=old_argmax.tolist(), replay_argmax=new_argmax.tolist(),
                           full_logits=error(a["logits"],b["logits"]),
                           layer0_state=error(a["layer"]["initial"],b["layer"]["initial"]),
                           layer0_verify_output=error(a["layer"]["verify_out"],b["layer"]["verify_out"]),
                           replay_before=b["ring_before"], replay_after=b["ring_after"],
                           verified_paths=dict(snapshot=a["paths"], replay=b["paths"])))
    exact_accepts = all(r["snapshot_committed"] == r["replay_committed"] for r in shared)
    accept_hist = Counter(x["snapshot_committed"] for x in shared)
    merges = sum(x["replay_before"]["is_flush"] for x in shared)
    output_a = json.loads((args.snapshot/"batches.jsonl").read_text().splitlines()[0])["requests"][0]["output"]
    output_b = json.loads((args.replay/"batches.jsonl").read_text().splitlines()[0])["requests"][0]["output"]
    divergence = next((i+1 for i, (x,y) in enumerate(zip(output_a,output_b)) if x!=y), None)
    if divergence is None and len(output_a)!=len(output_b):
        divergence = min(len(output_a),len(output_b))+1
    equal_model_tokens = divergence is None
    state_max = max(x["layer0_state"]["relative_l2"] for x in shared)
    passed = (len(shared)==len(left_paths)==len(right_paths) and exact_accepts and equal_model_tokens
              and all(accept_hist[k] for k in (1,4)) and (accept_hist[2] or accept_hist[3]) and merges > 0
              and state_max <= 1.e-4)
    result = dict(passed=bool(passed), shared_rounds=len(shared), snapshot_rounds=len(left_paths),
                  replay_rounds=len(right_paths), accept_hist=dict(accept_hist), merges=merges,
                  committed_tokens_equal=equal_model_tokens, first_output_divergence=divergence,
                  max_layer0_state_relative_l2=state_max, max_layer0_readout_abs=max(
                      x["layer0_verify_output"]["max_abs"] for x in shared),
                  max_logits_abs=max(x["full_logits"]["max_abs"] for x in shared),
                  max_logits_relative_l2=max(x["full_logits"]["relative_l2"] for x in shared),
                  argmax_rows_different=sum(sum(a!=b for a,b in zip(x["snapshot_argmax"],x["replay_argmax"]))
                                            for x in shared), rows=shared)
    write(args.output, result)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}), flush=True)
    assert passed, "fixed-prefix state, acceptance, or merge qualification did not pass"


if __name__ == "__main__":
    main()
