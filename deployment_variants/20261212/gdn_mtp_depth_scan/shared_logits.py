"""Compare the common causal positions of the fixed first verify chain."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch


def main(root):
    def first(k):
        path = root/f"results/qual-k{k}"
        checks = json.loads((path/"checks.json").read_text())
        trace, = [rows[0] for rid, rows in checks.items() if rid.startswith("replay-long-fixed-speed8-")]
        logits = torch.load(path/"first-shared-logits.pt", weights_only=True, map_location="cpu").float()
        assert logits.shape[0] == k+1 and trace["forced_column"] is None
        return trace, logits

    baseline, baseline_logits = first(3)
    data = []
    for k in range(1, 9):
        exit_path = root/f"ops/qual-k{k}.exit"
        if not exit_path.exists() or exit_path.read_text().strip() != "0":
            continue
        trace, logits = first(k)
        shared = min(len(logits), len(baseline_logits))
        assert trace["position"] == baseline["position"]
        assert trace["candidates"][:shared] == baseline["candidates"][:shared]
        comparisons = []
        for i in range(shared):
            ref = baseline_logits[i]
            delta = logits[i]-ref
            comparisons.append(dict(
                query_position=trace["position"]+i, candidate_token=trace["candidates"][i],
                relative_l2=float(delta.norm()/ref.norm().clamp_min(1e-12)),
                max_abs=float(delta.abs().max()), k3=baseline["target_logits"][i], measured=trace["target_logits"][i],
            ))
        data.append(dict(k=k, first_query=trace["position"], shared_rows=shared, positions=comparisons))
    analysis = root/"analysis"
    analysis.mkdir(exist_ok=True)
    (analysis/"shared-logits.json").write_text(json.dumps(data,indent=2)+"\n")
    print([(r["k"],r["shared_rows"],max(x["max_abs"] for x in r["positions"])) for r in data])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
