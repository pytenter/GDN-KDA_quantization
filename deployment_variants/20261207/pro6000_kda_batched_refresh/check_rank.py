"""Verify the GPU queue, stable old-block ranking and tail fill on SM120."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(HERE.parent / "pro6000_vllm_lq"),
                 str(HERE.parent / "pro6000_kda_f_optimized")]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()

    import torch
    from batch_rank import BatchRank
    from ranking import rank_remote
    from rift_indices import next_refresh_length

    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(17)
    evidence = []
    for history in ((4096, 4101, 4217, 4224, 4291, 4633), (8192, 8201, 8311, 8320, 8447, 8634)):
        n, page = len(history), 16
        capacities = (max(history) + page - 1) // page
        device = dict(device="cuda")
        table = torch.randperm(n * capacities, **device).to(torch.int32).reshape(n, capacities)
        cache = torch.randn((n * capacities, page, 1, 576), **device, dtype=torch.bfloat16)
        q = torch.randn((n, 16, 576), **device, dtype=torch.bfloat16)
        ls = torch.tensor(history, **device, dtype=torch.int32)
        position = ls - 1
        for scenario, due_values in (("mixed", [history[i] + (1 if i % 3 == 0 else -1) for i in range(n)]),
                                      ("empty", [h + 1 for h in history]), ("ties", list(history)),
                                      ("partial_tail_first", list(history))):
            keys, signal = (torch.zeros_like(cache), q) if scenario == "ties" else (cache, q)
            if scenario == "partial_tail_first":
                keys, signal = torch.zeros_like(cache), torch.ones_like(q)
                for i, h in enumerate(history):
                    old = h - 1024
                    tail = torch.arange(old - old % 128, old, **device)
                    keys[table[i, tail // page], tail % page, 0, :32] = 1
            initial = torch.arange(1024, **device).view(1, 1, -1).expand(n, 1, -1).clone()
            rank = BatchRank(initial.clone(), torch.tensor(due_values, **device, dtype=torch.int32), max(history))
            rank.refresh(signal, keys, table, ls, 576 ** -0.5)
            active = [i for i in range(n) if history[i] >= due_values[i]]
            assert rank.active[:len(active)].tolist() == active and rank.count.item() == len(active)
            for i in range(n):
                expected = (rank_remote(signal[i:i+1], position[i:i+1], keys, table[i], history[i], 576 ** -0.5)
                            if i in active else initial[i])
                assert torch.equal(expected, rank.selected[i]), (history, scenario, i)
                exp_due = next_refresh_length(history[i], due_values[i]) if i in active else due_values[i]
                assert rank.due[i].item() == exp_due
            evidence.append(dict(history=list(history), scenario=scenario, exact=len(active), active_rows=active))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
