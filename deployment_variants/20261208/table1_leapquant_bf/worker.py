"""Run one qualified B or F arm with a real rank-4 LeapQuant checkpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

import backend
from common import (BUDGET, CONTEXT, END_TOKENS, PROTOCOL_SHA256, PYTHON, SEEDS, SOURCE,
                    TARGET_STATE, case_dir, digest, frozen_protocol, physical_receipt, read, save,
                    settings, token_digest, utc)
from score_case import validate, verify_score


def setup(*, client):
    model, arm, phase = (os.environ[key] for key in ("LQ_MODEL", "LQ_ARM", "LQ_PHASE"))
    base, root, evidence = (Path(os.environ[key]) for key in ("LQ_BASE", "LQ_RUN", "LQ_ATTEMPT"))
    files, old = backend.configure(model, base, root, arm, evidence, phase == "gate", os.environ["CUDA_VISIBLE_DEVICES"])
    if not client:
        backend.install(model, arm, files, old, evidence, phase == "gate")
    return files, old


def request(engine, old, model, case, seed, sampler, cap, evidence, location, *, smoke):
    location.mkdir(parents=True, exist_ok=True)
    (location / "prompt-length.txt").write_text(str(len(case["ids"])) + "\n")
    pointer = evidence / "current-unit"
    pointer.write_text(str(location) + "\n")
    try:
        if model == "gdn":
            return old.generate(engine, case, seed, list(END_TOKENS[model]), sampler, location / "progress.json",
                                cap=cap, hold_eos=smoke)
        return old.generate(engine, case, sampler, seed, cap, location / "progress.json", check_budget=smoke)
    finally:
        pointer.unlink(missing_ok=True)


def qualify(engine, old, manifest, protocol, root, evidence):
    model, site, arm, phase = (manifest[key] for key in ("model", "site", "arm", "phase"))
    sampler = protocol["sampler"]
    warm = protocol["cases"]["aime26_01"]
    short = []
    for seed in SEEDS:
        short, timing = request(engine, old, model, warm, seed, sampler, 64, evidence,
                                evidence / f"short_{seed}", smoke=True)
        (evidence / "warmed").touch()
    assert timing["engine_meta"]["spec_verify_ct"] > 0
    info = engine.get_server_info()
    assert int(info["context_length"]) == CONTEXT[model] and int(info["max_total_num_tokens"]) >= CONTEXT[model]
    raw = evidence / "physical.json"
    physical_receipt(model, read(raw))
    if model == "gdn":
        if arm == "B":
            old.check_graph()
        else:
            attention = read(evidence / "target-attention.json")
            assert attention["cuda_graph"] and attention["layers"] == list(range(3, 32, 4))
            assert attention["path"] == "four causal split-KV decode rows"
            assert read(evidence / "mtp-weights.json")["shared_lm_head"]
            assert read(evidence / "presence.json")["presence"] == sampler["presence_penalty"]
        assert all(read(evidence / f"request-seed-{seed}.json")["explicit_seed_tensor"] for seed in SEEDS)
    proof = dict(passed=True, arm=arm, gpu=manifest["gpu"], target_state=TARGET_STATE,
                 physical_sha256=digest(raw), context=CONTEXT[model], allocated=int(info["max_total_num_tokens"]),
                 short_trace_sha256=token_digest(short))
    if phase == "gate":
        branches = read(evidence / "prefix-branches.json")
        assert branches["next_outputs_and_all_packed_fields_exact"] and branches["accepted_input_lengths"] == [1, 2, 3, 4]
        assert branches["start"] % 16 + 4 >= 16
        assert branches["layers"] == (24 if model == "gdn" else 18)
        save(evidence / "short-replay.json", dict(ids=short, sha256=token_digest(short), seed=3))
        if arm == "F":
            earlier = Path(read(root / "sites" / site / "admitted-B.json")["attempt"])
            previous = read(earlier / "short-replay.json")["ids"]
            if short != previous:
                diff = next((idx for idx, (a, b) in enumerate(zip(previous, short)) if a != b), min(len(previous), len(short)))
                save(evidence / "first-short-divergence.json", dict(first_position=diff, full=previous[diff:diff+4],
                                                                    guided=short[diff:diff+4]))
                raise ValueError(f"Different B/F tokens in under-2K smoke at position {diff}")
            proof["short_full_parity"] = True
        (evidence / "sample").write_text("long\n")
        case = protocol["cases"]["aime26_30"]
        long = evidence / "long"
        coverage = 4384 if (arm == "B" and model == "kda") else BUDGET + 320
        request(engine, old, model, case, 3, sampler, coverage - len(case["ids"]), evidence, long, smoke=True)
        proof["rollback"] = branches
        if model == "kda":
            proof["target_full_history"] = read(evidence / "target-full-history.json")
            actual = {}
            for stage in ("decode1", "decode2", "extend"):
                candidates = [read(path) for path in evidence.glob(f"reads-long-{stage}*-budget.json")]
                receipts = [row for row in candidates if row["history"] > (BUDGET + 128 if arm == "F" else 4096)]
                assert receipts, stage
                actual[stage] = receipts[-1]
                row = actual[stage]
                assert row["physical_ids_verified"] and row["visible_history"] == (BUDGET if arm == "F" else row["history"])
            proof["draft_history_receipts"] = actual
            if arm == "F":
                events = read(evidence / "target-refresh.json")
                assert len(events) >= 2 and all(row["target_layer"] == 23 and row["target_query_position"] == row["history"] - 1
                                                and row["target_map_is_distinct_cache"] for row in events)
                assert read(long / "refresh-0001.json")["ranking_source"] == "draft_initial"
                proof["target_refreshes"] = events
        elif arm == "F":
            proof["target_full_history"] = read(long / "target-full-history.json")
            selections = [read(path) for path in sorted(long.glob("refresh-*.json"))]
            assert len(selections) >= 3 and selections[0]["source"] == "draft"
            for row in selections[1:]:
                assert row["source"] == "target_final_full_attention" and row["target_layer"] == 31
                assert row["target_query_position"] == row["history"] - 1 and row["logical_positions_mapped_to_draft"]
            for stage in ("decode1", "decode2", "extend"):
                row = read(long / f"read-after-refresh-{stage}.json")
                assert row["count"] == BUDGET and row["actual_slots_match"] and row["verified_graph_replays"] > 0
            proof["target_refreshes"] = [{key: row[key] for key in ("source", "history", "target_layer", "target_query_position")}
                                         for row in selections[1:]]
    save(evidence / "qualified.json", proof)


def formal(engine, old, manifest, root, evidence, protocol, tokenizer, counter):
    model, site, arm = (manifest[key] for key in ("model", "site", "arm"))
    completed = []
    for question, seed in manifest["jobs"]:
        path = case_dir(root, site, arm, question, seed)
        if not (path / "result.json").is_file():
            case = protocol["cases"][question]
            save(evidence / "current.json", dict(question=question, seed=seed, started=utc()))
            print("Generating", arm, question, seed, flush=True)
            ids, timing = request(engine, old, model, case, seed, protocol["sampler"], case["cap"], evidence, path,
                                  smoke=False)
            timing.pop("end", None)
            refresh = counter.snapshot(path) if counter is not None else None
            save(path / "result.json", dict(model=model, site=site, arm=arm, question=question, seed=seed,
                 gpu=manifest["gpu"], target_state=TARGET_STATE, protocol_sha256=PROTOCOL_SHA256[model],
                 manifest_sha256=digest(evidence / "manifest.json"), attempt=str(evidence),
                 qualification_sha256=digest(evidence / "qualified.json"),
                 prompt_sha256=case["prompt_sha"], cap=case["cap"], output_ids=ids, output_sha256=token_digest(ids),
                 raw_text=tokenizer.decode(ids, skip_special_tokens=True),
                 end="eos" if ids[-1] in END_TOKENS[model] else "length", refresh=refresh, **timing))
        if not (path / "score.json").is_file():
            subprocess.run([str(PYTHON), "-B", str(SOURCE / "score_case.py"), str(path)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        _, seal = validate(path, protocol, model, site, arm, question, seed)
        verify_score(path, seal)
        completed.append([question, seed, digest(path / "score.json")])
        (evidence / "current.json").unlink(missing_ok=True)
        print("Scored", arm, question, seed, flush=True)
    return completed


def main():
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer

    files, old = setup(client=True)
    model, site, arm, phase = (os.environ[k] for k in ("LQ_MODEL", "LQ_SITE", "LQ_ARM", "LQ_PHASE"))
    base, root, evidence = (Path(os.environ[k]) for k in ("LQ_BASE", "LQ_RUN", "LQ_ATTEMPT"))
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    assert "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == gpu
    assert (torch.__version__, sglang.__version__) == ("2.9.1+cu128", "0.5.19")
    protocol = frozen_protocol(model, files["protocol"])
    args, target = backend.argv(model, base, old, int(os.environ["LQ_PORT"]))
    plan = read(root / "plan.json")
    assert plan["slots"][site]["gpu"] == gpu and plan["target_state"] == TARGET_STATE
    jobs = plan["slots"][site]["jobs"][arm] if phase == "formal" else []
    manifest = dict(model=model, site=site, arm=arm, phase=phase, target_state=TARGET_STATE, gpu=gpu,
                    protocol_sha256=PROTOCOL_SHA256[model], input_protocol=str(files["protocol"]),
                    draft_history=BUDGET if arm == "F" else "full", argv=args, target=str(target),
                    sampler=protocol["sampler"], jobs=jobs, plan_sha256=digest(root / "plan.json"),
                    codec_sha256=digest(files["codec"] / "leap_codec.py"),
                    verifier_sha256=digest(files["codec"] / "spec_adapter.py"),
                    torch=torch.__version__, sglang=sglang.__version__, started=utc())
    settings(manifest, arm)
    if phase == "formal":
        gate = Path(read(root / "sites" / site / f"admitted-{arm}.json")["attempt"])
        assert read(gate / "exit.json")["returncode"] == 0 and read(gate / "qualified.json")["passed"]
        previous = read(gate / "manifest.json")
        assert all(previous[key] == manifest[key] for key in ("target_state", "argv", "gpu", "codec_sha256", "verifier_sha256"))
    save(evidence / "manifest.json", manifest)
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    config = ServerArgs.from_cli_args(parser.parse_args(args))
    counter = backend.install(model, arm, files, old, evidence, phase == "gate", client=True)
    engine = sglang.Engine(server_args=config)
    try:
        qualify(engine, old, manifest, protocol, root, evidence)
        completed = []
        if phase == "formal":
            tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=model == "kda")
            completed = formal(engine, old, manifest, root, evidence, protocol, tokenizer, counter)
    finally:
        engine.shutdown()
    save(evidence / "complete.json", dict(arm=arm, phase=phase, site=site, jobs=completed, completed=utc()))


if __name__ == "__mp_main__":
    setup(client=False)
elif __name__ == "__main__":
    main()
