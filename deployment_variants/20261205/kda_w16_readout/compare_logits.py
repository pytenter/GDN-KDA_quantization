"""Compare untimed full-model logits on the forced-token 4K trajectory."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch


def compare(root, reference_name, candidate_name, report_name, enforce):
    paths = [root/f"logits-{name}" for name in (reference_name, candidate_name)]
    for path in paths:
        assert (path/"exit.code").read_text().strip() == "0"
    reference, variant = (
        torch.load(path/"logits.pt", weights_only=True, map_location="cpu") for path in paths)
    for key in ("offset", "forced_sha256", "prefill_sha256"):
        assert reference[key] == variant[key], key
    a, b = reference["logits"], variant["logits"]
    assert a.shape == b.shape and a.shape[0] == 256 and a.dtype == b.dtype
    rows = []
    squared_ref = squared_delta = 0.
    for i, (a_row, b_row) in enumerate(zip(a, b, strict=True)):
        aa, bb = a_row.float(), b_row.float()
        diff = aa-bb
        nonfinite = [int((~torch.isfinite(row)).sum()) for row in (aa, bb)]
        d2, a2 = float(diff.square().sum()), float(aa.square().sum())
        row = dict(decode_step=i+1, input_position=reference["offset"]+i,
                   nonfinite_dense=nonfinite[0], nonfinite_readout=nonfinite[1],
                   exact=bool(torch.equal(aa, bb)), same_argmax=int(aa.argmax())==int(bb.argmax()))
        if not any(nonfinite):
            squared_ref += a2
            squared_delta += d2
            row.update(max_abs=float(diff.abs().max()), rel_l2=(d2/max(a2, 1.e-30))**.5)
        rows.append(row)
    any_nonfinite = any(r["nonfinite_dense"] or r["nonfinite_readout"] for r in rows)
    aggregate = (squared_delta/max(squared_ref, 1.e-30))**.5
    max_relative = max((r["rel_l2"] for r in rows if "rel_l2" in r), default=None)
    report = dict(
        reference=reference_name,
        candidate=candidate_name,
        input_history_generated_tokens=4096,
        measured_decode_steps=len(rows),
        vocab_size=a.shape[1],
        logits_dtype=str(a.dtype),
        forced_sha256=reference["forced_sha256"],
        identical_prefill_sha256=reference["prefill_sha256"],
        first_exact_difference=next((r for r in rows if not r["exact"]), None),
        first_argmax_difference=next((r for r in rows if not r["same_argmax"]), None),
        num_argmax_differences=sum(not r["same_argmax"] for r in rows),
        nonfinite=any_nonfinite,
        relative_l2=aggregate,
        max_abs=max((r["max_abs"] for r in rows if "max_abs" in r), default=None),
        max_step_relative_l2=max_relative,
        gate=dict(relative_l2_limit=.01, peak_step_relative_l2_limit=.04),
        qualified=(not any_nonfinite and aggregate<.01 and max_relative is not None and max_relative<.04),
    )
    digests = {}
    for path in paths:
        with (path/"logits.pt").open("rb") as f:
            digests[path.name] = file_digest(f, "sha256").hexdigest()
    report["raw_logits_sha256"] = digests
    (root/f"{report_name}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (root/("logit_steps.jsonl" if report_name=="logit_qualification" else f"{report_name}_steps.jsonl")).write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in rows))
    print(json.dumps(report, allow_nan=False), flush=True)
    if enforce:
        assert report["qualified"]


def admit(root):
    layer = json.loads((root/"layer/layer_qualification.json").read_text())
    strict = json.loads((root/"logit_qualification.json").read_text())
    native_dense = json.loads((root/"logit_native_vs_dense.json").read_text())
    native_readout = json.loads((root/"logit_native_vs_readout.json").read_text())
    repeat = json.loads((root/"logit_dense_repeat.json").read_text())
    comparisons = (strict, native_dense, native_readout, repeat)
    for key in ("forced_sha256", "identical_prefill_sha256", "measured_decode_steps"):
        assert len({entry[key] for entry in comparisons}) == 1, key
    assert native_dense["reference"] == native_readout["reference"] == "native"
    assert repeat["first_exact_difference"] is None
    metrics = ("relative_l2", "max_step_relative_l2", "max_abs", "num_argmax_differences")
    bounded_by_existing_codec = all(native_readout[key] <= native_dense[key] for key in metrics)
    decision = dict(
        scope="same-token performance on the archived Ling 4K trajectory",
        qualified=bool(layer["qualified"] and not any(r["nonfinite"] for r in comparisons)
                       and bounded_by_existing_codec),
        basis="Compare the two quantized routes against the same native FP32 model on this input",
        initial_direct_vs_dense_absolute_gate_passed=strict["qualified"],
        direct_vs_dense_relative_l2=strict["relative_l2"],
        direct_vs_dense_argmax_differences=strict["num_argmax_differences"],
        old_vs_native={key: native_dense[key] for key in metrics},
        new_vs_native={key: native_readout[key] for key in metrics},
        dense_repeat_exact=True,
        bounded_by_existing_codec=bounded_by_existing_codec,
    )
    (root/"numeric_timing_admission.json").write_text(json.dumps(decision, indent=2)+"\n")
    print(json.dumps(decision), flush=True)
    assert decision["qualified"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--reference", default="dense")
    p.add_argument("--candidate", default="readout")
    p.add_argument("--report", default="logit_qualification")
    p.add_argument("--observe-only", action="store_true")
    p.add_argument("--admit", action="store_true")
    args = p.parse_args()
    if args.admit:
        admit(args.root)
    else:
        compare(args.root, args.reference, args.candidate, args.report, not args.observe_only)
