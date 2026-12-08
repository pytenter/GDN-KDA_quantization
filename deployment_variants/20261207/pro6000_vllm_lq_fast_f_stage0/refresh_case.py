"""Add one-scan target ranking to the isolated GDN shared-stage F runner."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import stage0_case

from stage0_case import HERE


def source_hashes():
    files = ("refresh_case.py", "refresh_one_scan.py")
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files}


def run(args):
    import torch

    import rift_vllm
    from fast_rift import FastTargetGuided
    from refresh_one_scan import rank_remote, warm_target_gather

    original = rift_vllm.rank_remote
    start = FastTargetGuided.start
    sources = source_hashes()
    calls = dict(prefill=0, target_refresh=0, shadow_exact=0, warmup_alignments=0)
    histories = []

    def warm_once(state, bound):
        start(state, bound)
        if (state.target is not None and len(state.requests) == args.batch
                and not any(state.prefilling) and min(state.prompts) >= stage0_case.LENGTH):
            keys, _ = rift_vllm._gqa_cache(state.target)
            tables = state.target_table(state.requests)
            calls["warmup_alignments"] = warm_target_gather(keys, tables, stage0_case.LENGTH)
            FastTargetGuided.start = start

    def one_scan(query, positions, key_cache, page_table, history, scale):
        if query.shape[0] == 64:
            calls["prefill"] += 1
            return original(query, positions, key_cache, page_table, history, scale)
        assert query.shape == (1, 16, 256) and key_cache.shape[2:] == (4, 256)
        assert not torch.cuda.is_current_stream_capturing()
        picked = rank_remote(query, positions, key_cache, page_table, history, scale)
        calls["target_refresh"] += 1
        if args.check:
            reference = original(query, positions, key_cache, page_table, history, scale)
            assert torch.equal(picked, reference), f"One-scan rank chose different target positions at {history}"
            calls["shadow_exact"] += 1
            histories.append(history)
        return picked

    rift_vllm.rank_remote = one_scan
    FastTargetGuided.start = warm_once
    try:
        stage0_case.run(SimpleNamespace(variant="shared_f", base=args.base, out=args.out,
                                        batch=args.batch, repeat=args.repeat, check=args.check))
    finally:
        rift_vllm.rank_remote = original
        FastTargetGuided.start = start

    read, save = stage0_case.run_case.read, stage0_case.run_case.measure.save
    manifest = read(args.out / "manifest.json")
    timing = read(args.out / "timing.json")
    before, after = (timing[f"selection_{edge}"] for edge in ("before", "after"))
    assert calls["prefill"] == before["initial"] == after["initial"] == args.batch
    assert calls["target_refresh"] == after["refreshes"] > before["refreshes"]
    assert calls["shadow_exact"] == (calls["target_refresh"] if args.check else 0)
    assert calls["warmup_alignments"] > 0
    assert sources == source_hashes()
    manifest["stage0_benchmark"]["refresh_path"] = "one_scan"
    manifest["refresh_benchmark"] = dict(variant="shared_refresh_f", source_sha256=sources,
                                          prefill="legacy_draft_query_64", target_refresh="one_scan")
    save(args.out / "manifest.json", manifest)
    save(args.out / "refresh_kernel.json", dict(implementation="refresh_one_scan.rank_remote",
         source_sha256=sources["refresh_one_scan.py"], calls=calls, shadow_histories=histories,
         timed_refreshes=after["refreshes"] - before["refreshes"],
         target_layer=after["target_layer"], target_last_refresh=after["last_refresh"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=Path(stage0_case.run_case.measure.DEFAULT_BASE))
    parser.add_argument("--batch", required=True, type=int, choices=(2, 32))
    parser.add_argument("--repeat", required=True, type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert (args.batch, args.repeat) == (2, 0) if args.check else args.batch == 32 and args.repeat > 0
    run(args)


if __name__ == "__main__":
    main()
