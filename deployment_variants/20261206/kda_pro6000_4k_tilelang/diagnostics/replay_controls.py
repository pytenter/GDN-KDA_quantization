"""Compare repeated fixed-model replays and the first measured divergence."""
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1] / "qualification"


def closed(folder):
    assert (folder / "exit.code").read_text().strip() == "0"
    return torch.load(folder / "fixed_logits.pt", map_location="cpu", weights_only=True)


def compare(reference, other):
    rows = {}
    for case, baseline in reference.items():
        candidate = other[case]
        assert baseline["positions"] == candidate["positions"]
        assert baseline["forced_ids"] == candidate["forced_ids"]
        x, y = (entry["logits"].float() for entry in (baseline, candidate))
        delta = x - y
        row_delta = delta.norm(dim=1) / x.norm(dim=1).clamp_min(1.e-12)
        steps = [baseline["positions"][i] for i in (row_delta > 0).nonzero().flatten().tolist()]
        disagreements = (x.argmax(dim=1) != y.argmax(dim=1)).sum().item()
        rows[case] = dict(relative_l2=(delta.norm() / x.norm()).item(),
                          peak_step_relative_l2=row_delta.max().item(), first_difference=steps[0] if steps else None,
                          steps=len(x), exact_steps=len(x) - len(steps), argmax_disagreements=disagreements)
    return rows


dense = closed(next(ROOT.glob("dense-dense-b2-r0-*")))
tilelang = closed(next(ROOT.glob("direct-tilelang-b2-r0-*")))
report = dict(dense_repeat=compare(dense, closed(ROOT / "dense-repeat")),
              tilelang_repeat_with_shadow=compare(tilelang, closed(ROOT / "real-layer-tilelang")),
              dense_tilelang=compare(dense, tilelang))
(ROOT / "logit_controls.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
for key, evidence in report.items():
    print(key, [(row["relative_l2"], row["exact_steps"], row["argmax_disagreements"]) for row in evidence.values()])
