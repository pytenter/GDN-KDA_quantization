"""Validate and score one corrected AIME26 trajectory with the frozen scorer."""

from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
import sys

from common import (BUDGET, END_TOKENS, GOLD_SHA256, PROTOCOL_SHA256, SCORER_ROOT, SCORER_SHA256,
                    TARGET_STATE, digest, physical_receipt, read, save, settings, token_digest)


def validate(path, protocol, model, site, arm, question, seed):
    output = read(path / "result.json")
    assert tuple(output[k] for k in ("model", "site", "arm", "question", "seed")) == (model, site, arm, question, seed)
    case, sampler = protocol["cases"][question], protocol["sampler"]
    assert output["target_state"] == TARGET_STATE and output["protocol_sha256"] == PROTOCOL_SHA256[model]
    assert (output["prompt_sha256"], output["cap"]) == (case["prompt_sha"], case["cap"])
    ids = output["output_ids"]
    assert 0 < len(ids) <= case["cap"] and token_digest(ids) == output["output_sha256"]
    stops = END_TOKENS[model]
    assert not any(token in stops for token in ids[:-1])
    end = "eos" if ids[-1] in stops else "length"
    assert output["end"] == end and (end == "eos" or len(ids) == case["cap"])
    assert output["engine_meta"]["spec_verify_ct"] > 0 and not output["engine_meta"]["num_retractions"]
    options = dict(temperature=sampler["temperature"], top_k=sampler["top_k"], top_p=sampler["top_p"],
                   repetition_penalty=sampler.get("repetition_penalty", 1.0), sampling_seed=seed,
                   max_new_tokens=case["cap"], ignore_eos=False, no_stop_trim=True, stop_token_ids=list(stops))
    if model == "gdn":
        options["presence_penalty"] = sampler["presence_penalty"]
    assert output["sampling_params"] == options
    attempt = Path(output["attempt"])
    manifest = read(attempt / "manifest.json")
    settings(manifest, arm)
    assert manifest["gpu"] == output["gpu"] and manifest["phase"] == "formal"
    assert output["manifest_sha256"] == digest(attempt / "manifest.json")
    qualifier = read(attempt / "qualified.json")
    assert qualifier["passed"] and qualifier["target_state"] == TARGET_STATE
    physical_receipt(model, read(attempt / "physical.json"))
    assert qualifier["physical_sha256"] == digest(attempt / "physical.json")
    assert output["qualification_sha256"] == digest(attempt / "qualified.json")
    if arm == "F" and len(case["ids"]) + len(ids) > BUDGET + 128 + 12:
        if model == "gdn":
            assert output["refresh"]["decode"] >= 2
        else:
            initial = read(path / "refresh-0001.json")
            refresh = read(path / "refresh-0002.json")
            assert initial["ranking_source"] == "draft_initial" and refresh["ranking_source"] == "last_accepted_target_query"
    return output, dict(model=model, site=site, arm=arm, question=question, seed=seed, end=end,
                        tokens=len(ids), result_sha256=digest(path / "result.json"), gpu=output["gpu"],
                        target_state=TARGET_STATE, protocol_sha256=PROTOCOL_SHA256[model])


def verify_score(path, seal):
    row = read(path / "score.json")
    assert read(path / "validated.json") == seal and all(row[k] == v for k, v in seal.items())
    assert row["scorer_sha256"] == SCORER_SHA256 and row["gold_sha256"] == GOLD_SHA256
    assert type(row["correct"]) is bool
    return row


def score(path):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    from transformers import AutoTokenizer

    result = read(path / "result.json")
    model, site, arm, question, seed = (result[k] for k in ("model", "site", "arm", "question", "seed"))
    manifest = read(Path(result["attempt"]) / "manifest.json")
    protocol_file = Path(manifest["input_protocol"])
    assert digest(protocol_file) == PROTOCOL_SHA256[model]
    output, seal = validate(path, read(protocol_file), model, site, arm, question, seed)
    if (path / "score.json").is_file():
        return verify_score(path, seal)
    tokenizer = AutoTokenizer.from_pretrained(manifest["target"], local_files_only=True,
                                               trust_remote_code=model == "kda")
    text = tokenizer.decode(output["output_ids"], skip_special_tokens=True)
    assert text == output["raw_text"]
    source, gold = SCORER_ROOT / "aime26_scorer_v4.py", SCORER_ROOT / "manifests/aime26_frozen_source.jsonl"
    assert digest(source) == SCORER_SHA256 and digest(gold) == GOLD_SHA256
    spec = importlib.util.spec_from_file_location("frozen_v4", source)
    scorer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scorer
    spec.loader.exec_module(scorer)
    references = {row["problem_id"]: row for row in map(json.loads, gold.read_text().splitlines())}
    reference = references[question]
    finish = "stop" if model == "kda" and seal["end"] == "eos" else seal["end"]
    parsed = scorer.extract_v4(text, termination_reason=finish, problem_text=reference["problem"])
    if (path / "validated.json").is_file():
        assert read(path / "validated.json") == seal
    else:
        save(path / "validated.json", seal)
    row = dict(**seal, correct=bool(scorer.compare_with_gold(parsed, reference["answer"])),
               abstained=parsed.status == "ABSTAIN", answer=parsed.normalized_value,
               scorer_sha256=SCORER_SHA256, gold_sha256=GOLD_SHA256)
    save(path / "score.json", row)
    return row


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("path", type=Path)
    score(parser.parse_args().path)
