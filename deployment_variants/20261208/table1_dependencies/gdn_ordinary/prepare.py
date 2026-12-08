"""Audit archived seed 1/2 evidence before freezing the two-card queue."""
from collections import Counter
import csv
import re

from table1_common import (CAP, CONTEXT, DEVICES, GOLD, MODES, PROTOCOL, QUESTIONS, ROOT, SCORER,
                    SEEDS, STUDY, TARGET_CONFIG, WEIGHT_INDEX, digest, frozen_inputs, read, save,
                    verify_unit)

RELEASE = ROOT / "history"
OLD_RUNS = {"FP": "gdn-mixed-fp", "I8": "gdn-mixed-i8", "DAMP16": "gdn-mixed-damp16",
            "NativeB": "gdn-w16-bcd-b"}
BASES = [STUDY / "run/gdn_sglang/endpoints/formal",
         *(p / "formal" for p in sorted((STUDY / "run/gdn_three_rentals_20261202/incoming").iterdir()))]
LEAP = STUDY / "run/gdn_leapquant_aime26_abd_20261205"


def hash_field(value):
    assert re.fullmatch(r"[0-9a-f]{64}", value), value
    return value


def assert_native_run(run):
    assert run["model"] == "gdn" and run["context_budget"] == CONTEXT
    assert run["lifecycle"] == "complete" and run["planned_cases"] == 60
    assert run["protocol_digests"] == [PROTOCOL] and run["seeds"] == [1, 2]
    assert run["sampling"]["stop_ids"] == [248044, 248046]
    ckpt = run["target_checkpoint"]["checkpoint_identity"]
    assert (ckpt["config.json"], ckpt["model.safetensors.index.json"]) == (TARGET_CONFIG, WEIGHT_INDEX)
    assert run["state"] == dict(axis="C128", basis="native", codec="native_int8", protected_channels=0,
                                writeback_steps=16)
    assert run["decoding"] == dict(strategy="NEXTN", history="full", steps=3, draft_slots=4,
                                  draft_top_k=1, accumulated_accept_threshold=1.0, single_accept_threshold=1.0)
    runs = [r for r in run["runtime_argv_projection"] if r["options"]["context-length"] == str(CONTEXT)]
    assert runs and all(r["options"]["enable-deterministic-inference"] and r["options"]["disable-radix-cache"]
                        and r["protocol_sha256"] == PROTOCOL for r in runs)


def archive_rows(protocol):
    import json
    manifests = {r["run_id"]: r for r in map(json.loads, (RELEASE / "runs.jsonl").read_text().splitlines())}
    assert_native_run(manifests[OLD_RUNS["NativeB"]])
    for mode, file in (("FP", "mixed.csv"), ("I8", "mixed.csv"), ("DAMP16", "mixed.csv"), ("NativeB", "w16.csv")):
        with (RELEASE / file).open() as fd:
            rows = [r for r in csv.DictReader(fd) if r["run_id"] == OLD_RUNS[mode] and r["state"] == "scored"]
        assert len(rows) == len({(r["question"], r["seed"]) for r in rows}) == 60
        for row in rows:
            case = protocol["cases"][row["question"]]
            seed = int(row["seed"])
            assert seed in (1, 2) and row["output_cap"] == str(CAP)
            assert (row["protocol_sha256"], row["scorer_sha256"], row["gold_sha256"]) == (PROTOCOL, SCORER, GOLD)
            assert row["prompt_sha256"] == case["prompt_sha"] and int(row["prompt_tokens"]) == len(case["ids"])
            assert row["correct"] in ("0", "1") and row["stop_reason"] in ("eos", "length")
            assert row["evidence"] == "result_validated_score_sha256"
            record = dict(question=case["id"], seed=seed, mode=mode, correct=row["correct"] == "1",
                          finish=row["stop_reason"], output_tokens=int(row["output_tokens"]),
                          prompt_tokens=len(case["ids"]), input_sha256=case["prompt_sha"],
                          run_id=row["run_id"], published_path=file)
            for field in ("output_sha256", "result_sha256", "validated_sha256", "score_sha256"):
                record[field] = hash_field(row[field])
            if mode != "NativeB":
                rel = f"{case['id']}/{seed}/{mode}"
                candidates = [base / rel for base in BASES if (base / rel / "result.json").is_file()]
                matches = [p for p in candidates if digest(p / "result.json") == record["result_sha256"]]
                assert matches, f"Missing pinned archive payload {rel}"
                verified = verify_unit(matches[0], case, mode, seed)
                assert all(verified[k] == record[k] for k in verified.keys() & record.keys())
                record.update(verified, evidence="rechecked_source_triplet")
            else:
                record["evidence"] = "published_hash_linked_triplet"
            yield record


def leap_rows(protocol):
    assert all((LEAP / "owners" / f"gpu{i}" / "exit.code").read_text().strip() == "0" for i in (0, 1))
    plan = read(LEAP / "plan.json")
    assert plan["A"] == "ordinary" and plan["output_cap"] == CAP and plan["protocol_sha256"] == PROTOCOL
    assert plan["generation_seeds"] == [1, 2] and not plan["deterministic_inference"]
    with (RELEASE / "leap.csv").open() as fd:
        rows = [r for r in csv.DictReader(fd) if r["method"] == "A"]
    assert len(rows) == len({(r["problem_id"], r["seed"]) for r in rows}) == 60
    for row in rows:
        case = protocol["cases"][row["problem_id"]]
        seed = int(row["seed"])
        path = LEAP / "endpoints" / "formal" / case["id"] / str(seed) / "A"
        verified = verify_unit(path, case, "A", seed)
        assert verified["result_sha256"] == row["result_sha256"] and verified["score_sha256"] == row["score_sha256"]
        assert verified["output_sha256"] == row["output_sha256"] and verified["correct"] == (row["correct"] == "True")
        verified.update(mode="LeapQuant", run_id=LEAP.name, published_path="leap.csv",
                        evidence="rechecked_source_triplet")
        yield verified


def main():
    protocol = frozen_inputs()
    history = sorted([*archive_rows(protocol), *leap_rows(protocol)], key=lambda r: (r["mode"], r["seed"], r["question"]))
    prior = {(r["mode"], r["question"], r["seed"]) for r in history}
    assert len(prior) == len(history) == 300
    intended = {(mode, q, seed) for mode in MODES for q in QUESTIONS for seed in SEEDS}
    slots = {}
    for slot, gpu in enumerate(DEVICES):
        questions = QUESTIONS[slot::2]
        jobs = {m: [[q, sd] for sd in SEEDS for q in questions if (m, q, sd) not in prior] for m in MODES}
        slots[str(slot)] = dict(gpu=gpu, questions=questions, jobs=jobs)
    planned = [(m, q, s) for card in slots.values() for m, jobs in card["jobs"].items() for q, s in jobs]
    assert len(set(planned)) == len(planned) == len(intended - prior) and set(planned) == intended - prior
    save(ROOT / "history.json", history)
    save(ROOT / "plan.json", dict(model="Qwen3.5-9B", protocol_sha256=PROTOCOL, scorer_sha256=SCORER,
                                  gold_sha256=GOLD, published_git_commit=(RELEASE / "git_head.txt").read_text().strip(),
                                  published_inputs={p.name: digest(p) for p in sorted(RELEASE.iterdir())},
                                  history_sha256=digest(ROOT / "history.json"), context=CONTEXT, max_output=CAP,
                                  declared_modes=list(MODES), seeds=SEEDS, slots=slots, expected=len(intended),
                                  reuse=len(prior), pending=len(planned)))
    print(Counter((r["mode"], r["seed"], r["evidence"]) for r in history))
    print(f"planned={len(intended)} historical={len(history)} pending={len(planned)}")


if __name__ == "__main__":
    main()
