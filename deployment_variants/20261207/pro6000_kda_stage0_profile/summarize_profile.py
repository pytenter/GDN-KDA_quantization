"""Compute per-round GPU intervals from the independent CUDA-event runs."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def stats(group):
    all_rounds = [r for profile in group for r in profile["rounds"]]
    audit = [r["history_read_audit"] for r in all_rounds if r["history_read_audit"] is not None]
    rounds = [r for r in all_rounds if r["history_read_audit"] is None]
    for r in rounds:
        assert len(r["gpu_ms"]["draft_attention"]) == len(r["gpu_ms"]["draft_forward"]) == 3
    def by_stage(name):
        return [mean((r["gpu_ms"][name][s] or 0) for r in rounds) for s in range(3)]

    stages = {name: by_stage(name) for name in ("draft_attention", "draft_forward", "native_pages",
                                               "rift_update", "rift_indices")}
    events = [ms for r in rounds for ms in r["rank_ms"]]
    return dict(repeats=len(group), measured_rounds=len(rounds), audit_rounds=len(audit),
                per_stage_gpu_ms=stages, total_gpu_ms={k:sum(v) for k,v in stages.items()},
                preparation_gpu_ms=sum(sum(stages[n]) for n in ("native_pages", "rift_update", "rift_indices")),
                selection_gpu_ms=mean(r["gpu_ms"]["rift_selection"] or 0 for r in rounds),
                rank_gpu_ms=sum(events)/len(rounds), rank_gpu_ms_per_refresh=mean(events) if events else None,
                selection_host_ms=mean(r["rift_selection_host_ms"] or 0 for r in rounds),
                target_graph_gpu_ms=mean(r["gpu_ms"]["target_graph"] for r in rounds),
                native_shape_audit=audit,
                refresh_calls_per_run=[sum(r["rank_calls"] for r in p["rounds"]) for p in group])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--prototype", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = {}
    for folder, sampled in ((args.baseline, False), (args.prototype, True)):
        if folder is None:
            continue
        for path in sorted(folder.glob("profile-*/profile.json" if sampled else "*/profile.json")):
            parent = path.parent
            assert read(parent/"exit.json")["returncode"] == 0
            data = read(path)
            raw = read(parent/"timing.json")
            assert data["batch"] == 64 and len(data["rounds"]) == 64
            assert raw["active_rows"] == [[64, 256, 64]] and not raw["preemptions"]
            assert [r["committed"] for r in data["rounds"]] == raw["per_round"]
            arm = "sampled_f" if sampled else data["arm"]
            graphs = 1 if arm == "B" else 4
            assert raw["graph_replays_per_round"] == [graphs]*64
            if sampled:
                proof = read(parent/"sampled_stage0.json")
                assert proof["mode"] == "profile" and proof["decode_counts"]["read_query_rows"] == 64*64
            groups.setdefault((data["length"], arm), []).append(data)
    rows = [dict(length=n, arm=arm, **stats(items)) for (n, arm), items in sorted(groups.items())]
    assert len(rows) == (6 if args.prototype else 4)
    assert all(x["repeats"] == (1 if x["arm"] == "sampled_f" else 2) for x in rows)
    args.out.write_text(json.dumps(dict(unit="ms/round unless noted", round_statistic="mean", rows=rows),
                                   ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
