"""Observe real-model logits on an identical forced token stream outside formal timing."""
import json
from pathlib import Path

import torch


class Audit:
    def __init__(self, out, steps, batch):
        self.out = out
        self.steps = steps
        self.batch = batch
        self.forced = json.loads((Path(__file__).resolve().parents[1] / "qualification/forced.json").read_text())
        self.logits = {}

    def install(self, scheduler_type):
        original = scheduler_type._relay_forward_payload

        def relay(scheduler, batch, req_pool_indices, result):
            reqs = batch.reqs
            if result.has_sampled_token_ids and reqs and all(r.rid.startswith("m0_") for r in reqs):
                ids = result.next_token_ids
                assert ids.numel() == len(reqs)
                choices = []
                before = [len(req.output_ids) for req in reqs]
                for req, position in zip(reqs, before):
                    case = req.rid.split("_", 2)[-1]
                    choices.append(self.forced[case][position])
                if batch.forward_mode.is_decode() and len(reqs) == self.batch:
                    assert result.can_run_cuda_graph
                    logits = result.logits_output.next_token_logits.detach().cpu()
                    for req, position, row in zip(reqs, before, logits):
                        self.logits.setdefault(req.rid, {})[position] = row.clone()
                ids.copy_(torch.tensor(choices, dtype=ids.dtype, device=ids.device).reshape_as(ids))
            return original(scheduler, batch, req_pool_indices, result)

        scheduler_type._relay_forward_payload = relay

    def finalize(self, reqs, positions):
        traces = {}
        for req in reqs:
            case = req.rid.split("_", 2)[-1]
            chosen = list(req.output_ids)
            assert chosen == self.forced[case][:len(chosen)]
            first = positions[req.rid]
            keys = list(range(first, first + self.steps))
            traces[case] = dict(logits=torch.stack([self.logits[req.rid][i] for i in keys]),
                                positions=keys, forced_ids=chosen)
        torch.save(traces, self.out / "fixed_logits.pt")
