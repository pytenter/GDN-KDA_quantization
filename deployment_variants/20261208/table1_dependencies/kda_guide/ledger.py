"""Validated receipts for the original four parents and the two new native W16 arms."""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from archive import BASE, GOLD, PROTOCOL, SCORER, digest, hashes, load, verified_protocol, verify

ROOT = Path(__file__).resolve().parents[1]
OLD = BASE / "run/ling_kda_256k_ordinary_s123_20261205"
PYTHON = (Path(os.environ.get("RECURRENT_STUDY_RUNTIME", "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26")) / "bin/python")
REF = Path("/srv/recurrent-assets/worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1")
ORDINARY = ("fp", "r128", "damp16", "leap")
SPECULATIVE = ("native_full", "native_f2048")
MODES = ORDINARY + SPECULATIVE
SEEDS = (1, 2, 3)
BUDGET = 2048


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(data, fp, sort_keys=True, ensure_ascii=False, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def table_plan():
    doc = load(ROOT / "plan.json")
    assert doc["protocol_sha256"] == PROTOCOL and doc["context"] == 262144 and doc["reserve"] == 512
    assert doc["seeds"] == list(SEEDS) and doc["expected"] == 540 and doc["planned_native_nextn"] == 180
    assert doc["ordinary_campaign_sha256"] == digest(OLD / "campaign.json")
    candidates = []
    for site in doc["slots"].values():
        q = site["questions"]
        assert len(q) == len(set(q)) == 10
        candidates += q
        goal = {(question, seed) for question in q for seed in SEEDS}
        assert set(site["jobs"]) == set(SPECULATIVE)
        assert all(len(v) == len(goal) == 30 and set(map(tuple, v)) == goal for v in site["jobs"].values())
    assert set(candidates) == set(verified_protocol()["cases"]) and len(candidates) == 30
    return doc


def historical(slot):
    doc = table_plan()
    known = verify(slot)
    assert known["gpu"] == doc["slots"][slot]["gpu"] and known["fit_sha256"] == doc["fit_sha256"]
    assert {q for q, _ in known["owned"]} == set(doc["slots"][slot]["questions"])
    baseline = OLD / "archive" / f"{slot}.json"
    assert digest(baseline) == load(OLD / "campaign.json")["archive"][slot] and load(baseline) == known
    # Use the existing verifier against the actual parent files. It also verifies the five referenced INT8 scores.
    check = subprocess.run([str(PYTHON), "-B", str(OLD / "source/records.py"), "snapshot", slot, "1"], cwd=OLD,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, check=True)
    snapshot = json.loads(check.stdout)
    assert snapshot["campaign_sha256"] == doc["ordinary_campaign_sha256"] and snapshot["slot"] == slot
    by_case = {}
    cases = verified_protocol()["cases"]
    for record in (*known["configs"]["fp"], *known["configs"]["leap"], *snapshot["scored"]):
        key = (record["config"], record["question"], record["seed"])
        assert key not in by_case and key[0] in ORDINARY and key[1] in doc["slots"][slot]["questions"]
        case = cases[key[1]]
        assert record["cap"] == case["cap"] and record["prompt_sha256"] == case["prompt_sha"]
        assert type(record["correct"]) is bool
        by_case[key] = dict(record, slot=slot, cohort="verified_parent")
    prior = OLD / "round1.exit"
    counts = Counter(r["config"] for r in by_case.values())
    if prior.is_file() and prior.read_text().strip() == "0":
        assert not snapshot["missing"] and counts == {mode:30 for mode in ORDINARY}
    return dict(rows=list(by_case.values()), gaps=snapshot["missing"], old_exit=prior.read_text().strip() if prior.is_file() else None)


def unit(mode, question, seed):
    return ROOT / "endpoints" / mode / question / str(seed)


def validated(path, slot, mode, q, seed, protocol):
    payload = path / "result.json"
    row = load(payload)
    assert (row["config"], row["question"], row["seed"], row["slot"]) == (mode,q,seed,slot)
    assert row["gpu"] == table_plan()["slots"][slot]["gpu"] and row["protocol_sha256"] == PROTOCOL
    case, sampler = protocol["cases"][q], protocol["sampler"]
    assert row["prompt_sha256"] == case["prompt_sha"] and row["cap"] == case["cap"]
    ids = row["output_ids"]
    assert ids and len(ids) <= case["cap"] and row["output_sha256"] == hashes(ids)
    eos = sampler["EOS"]
    assert eos not in ids[:-1]
    assert (row["termination"] == "eos" and ids[-1] == eos) or (
        row["termination"] == "length" and ids[-1] != eos and len(ids) == case["cap"])
    params = row["sampling_params"]
    assert params == dict(temperature=sampler["temperature"], top_k=sampler["top_k"], top_p=sampler["top_p"],
         repetition_penalty=sampler["repetition_penalty"], sampling_seed=seed, max_new_tokens=case["cap"],
         ignore_eos=False, no_stop_trim=True, stop_token_ids=[eos])
    assert row["engine_meta"]["spec_verify_ct"] > 0 and not row["engine_meta"]["num_retractions"]
    assert row["engine_meta"]["completion_tokens"] == len(ids)
    manifest = Path(row["attempt"]) / "manifest.json"
    qual = manifest.with_name("qualified.json")
    assert digest(manifest) == row["manifest_sha256"] and digest(qual) == row["qualification_sha256"]
    physical = load(qual)
    assert physical["mode"] == mode and physical["gpu"] == row["gpu"] and physical["passed"]
    assert load(manifest)["config"] == mode
    if mode == "native_f2048" and len(ids) + len(case["ids"]) > BUDGET + 128 + 12:
        route = load(path / "target-query-route.json")
        assert route["target_layer"] == 23 and route["selected_positions"] == BUDGET
        assert route["target_query_position"] == route["history"] - 1
        assert route["target_cache_is_distinct"] and route["logical_indices"]
    return dict(config=mode, question=q, seed=seed, slot=slot, cap=case["cap"], tokens=len(ids),
                prompt_sha256=case["prompt_sha"], output_sha256=row["output_sha256"], gpu=row["gpu"],
                result_sha256=digest(payload), protocol_sha256=PROTOCOL, termination=row["termination"])


def verified_score(path, slot, mode, q, seed, protocol):
    seal = validated(path, slot, mode, q, seed, protocol)
    assert load(path / "validated.json") == seal
    score = load(path / "score.json")
    assert all(score[key] == value for key,value in seal.items())
    assert score["scorer_sha256"] == SCORER and score["gold_sha256"] == GOLD and type(score["correct"]) is bool
    return dict(seal, correct=score["correct"], abstained=score["abstained"], cohort="new_native_w16",
                validated_sha256=digest(path/"validated.json"), score_sha256=digest(path/"score.json"))


def score_case(slot, mode, q, seed):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    from transformers import AutoTokenizer

    assert [q,seed] in table_plan()["slots"][slot]["jobs"][mode]
    path = unit(mode,q,seed)
    if (path / "score.json").exists():
        return verified_score(path, slot, mode, q, seed, verified_protocol())
    seal = validated(path, slot, mode, q, seed, verified_protocol())
    row = load(path / "result.json")
    target = load(BASE/"ops/models-ready.json")["target"]
    text = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=True).decode(
        row["output_ids"], skip_special_tokens=True)
    assert text == row["raw_text"]
    scorer, gold = REF/"aime26_scorer_v4.py", REF/"manifests/aime26_frozen_source.jsonl"
    assert digest(scorer) == SCORER and digest(gold) == GOLD
    ref = next(r for r in map(json.loads, gold.read_text().splitlines()) if r["problem_id"] == q)
    spec = importlib.util.spec_from_file_location("frozen_v4", scorer)
    v4 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = v4
    spec.loader.exec_module(v4)
    result = v4.extract_v4(text, termination_reason="length" if seal["termination"] == "length" else "stop",
                           problem_text=ref["problem"])
    if (path/"validated.json").is_file():
        assert load(path/"validated.json") == seal
    else:
        save(path/"validated.json", seal)
    save(path/"score.json", dict(**seal, correct=bool(v4.compare_with_gold(result,ref["answer"])),
         abstained=result.status=="ABSTAIN", answer=result.normalized_value, scorer_sha256=SCORER, gold_sha256=GOLD))
    return verified_score(path, slot, mode, q, seed, verified_protocol())


def snapshot(slot):
    history = historical(slot)
    specification = table_plan()["slots"][slot]
    protocol = verified_protocol()
    current = ROOT / "current.json"
    scored, missing = [], []
    for mode, jobs in specification["jobs"].items():
        for q,seed in jobs:
            path = unit(mode,q,seed)
            try:
                if (path/"score.json").is_file():
                    scored.append(verified_score(path,slot,mode,q,seed,protocol))
                    continue
                state = ("awaiting_score" if (path/"result.json").is_file() else
                         "generation_started" if (path/"start.json").is_file() else "scheduled")
                if (path/"failure.json").is_file():
                    state = "failed"
                missing.append(dict(config=mode, question=q, seed=seed, state=state))
            except (ValueError, AssertionError, OSError, KeyError) as exc:
                missing.append(dict(config=mode, question=q, seed=seed, state="verification_failure", error=str(exc)[:150]))
    return dict(slot=slot, gpu=specification["gpu"], stamp=utc(), history=history, scored=scored, missing=missing,
                current=load(current) if current.is_file() else {"phase":"not_started"})


if __name__ == "__main__":
    action, slot, *args = sys.argv[1:]
    if action == "score":
        mode, question, seed=args
        score_case(slot,mode,question,int(seed))
    elif action == "snapshot":
        print(json.dumps(snapshot(slot)))
    else:
        raise ValueError(action)
