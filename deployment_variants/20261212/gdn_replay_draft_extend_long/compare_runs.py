"""Compare the two continuous trajectories under the same measurement protocol."""

from argparse import ArgumentParser
from pathlib import Path

from reduce_long import read
from runner import write


def compare(root):
    old_dir = root / "results/capture"
    new_dir = root / "results/winner"
    manifests = [read(d / "manifest.json") for d in (old_dir, new_dir)]
    for m in manifests:
        m.pop("command")
        for flag in ("--model-path", "--speculative-draft-model-path"):
            m["argv"][m["argv"].index(flag) + 1] = m["checkpoint"]
        inputs, = m["inputs"]
        assert inputs["prompt_tokens"] == 178
        assert m["batch"] == 1 and m["max_new_tokens"] == 81920 and m["ignore_eos"]
    assert manifests[0] == manifests[1]
    old, new = (read(root / f"{name}long-summary.json") for name in ("old-", ""))
    for folder in (old_dir, new_dir):
        protocol = read(folder / "split-protocol.json")
        assert protocol["split_count"] == 32 and protocol["replay_ring"] == 16
        assert protocol["target_history"] == protocol["draft_history"] == "full"
        assert protocol["candidate_positions"] == 4
    assert old["output_tokens"] == new["output_tokens"] == 81920
    rows = []
    for before, after in zip(old["windows"], new["windows"], strict=True):
        assert before["point"] == after["point"]
        rows.append(dict(
            point=before["point"],
            old_tok_s=before["tok_s"],
            new_tok_s=after["tok_s"],
            throughput_change_pct=100 * (after["tok_s"] / before["tok_s"] - 1),
            old_wall_ms_per_round=before["wall_ms_per_round"],
            new_wall_ms_per_round=after["wall_ms_per_round"],
            old_submitted_per_round=before["submitted_per_round"],
            new_submitted_per_round=after["submitted_per_round"],
            old_draft_extend_gpu_ms=before["gpu_ms_per_round"]["draft_extend"],
            new_draft_extend_gpu_ms=after["gpu_ms_per_round"]["draft_extend"],
            old_draft_extend_attention_ms=before["gpu_ms_per_round"]["draft_extend_attention"],
            new_draft_extend_attention_ms=after["gpu_ms_per_round"]["draft_extend_attention"],
        ))
    w40, w80 = rows[1:]
    assert (w40["point"], w80["point"]) == (40960, 81920)
    write(root / "comparison.json", dict(
        windows=rows,
        old_40k_to_80k_pct=100 * (w80["old_tok_s"] / w40["old_tok_s"] - 1),
        new_40k_to_80k_pct=100 * (w80["new_tok_s"] / w40["new_tok_s"] - 1),
        old_40k_to_80k_tok_s=w80["old_tok_s"] - w40["old_tok_s"],
        new_40k_to_80k_tok_s=w80["new_tok_s"] - w40["new_tok_s"],
        output_first_fork=new["capture_vs_winner_first_token_fork"],
        old_first_eos=old["first_eos"], new_first_eos=new["first_eos"],
    ))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    compare(p.parse_args().directory)
