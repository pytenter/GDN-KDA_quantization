"""Revalidate archived LeapQuant-B scores before using them in Table 1."""

from argparse import ArgumentParser
from pathlib import Path

from backend import paths
from common import (END_TOKENS, GOLD_SHA256, KDA_RELEASE_SHA256, PROTOCOL_SHA256, QUESTIONS, SCORER_SHA256,
                    TARGET_STATE, VERIFY_ARGS, digest, frozen_protocol, physical_receipt, read, save, token_digest)


def export(model, base, output):
    files = paths(model, base)
    prior = files["prior"]
    protocol = frozen_protocol(model, files["protocol"])
    if model == "gdn":
        for slot in (0, 1):
            assert (prior / "owners" / f"gpu{slot}" / "exit.code").read_text().strip() == "0"
        release = digest(prior / "BACKEND_SHA256SUMS")
    else:
        release = digest(files["codec"] / "SHA256SUMS")
        assert release == KDA_RELEASE_SHA256
        attempt = Path((prior / "attempts/B/current").read_text().strip())
        assert (attempt / "exit.code").read_text().strip() == "0"
        complete = read(prior / "endpoints/B/complete.json")
        assert complete["scored"] == 60 and complete["method"] == "Ling_LeapQuant_W16_R4_NEXTN_B"
    parents = {}
    rows = []
    for question in QUESTIONS:
        for seed in (1, 2):
            if model == "gdn":
                case_path = prior / "endpoints/formal" / question / str(seed) / "B"
            else:
                case_path = prior / "endpoints/B" / question / str(seed)
                assert complete["records"][f"{question}/{seed}"] == digest(case_path / "score.json")
            payload = case_path / "result.json"
            row = read(payload)
            score, seal = (read(case_path / name) for name in ("score.json", "validated.json"))
            case = protocol["cases"][question]
            assert row["scope"] == "formal" and (row["question"], row["seed"]) == (question, seed)
            expected_method = "B" if model == "gdn" else "Ling_LeapQuant_W16_R4_NEXTN_B"
            assert row["method"] == score["method"] == seal["method"] == expected_method
            assert row["protocol_sha256"] == seal["protocol_sha256"] == PROTOCOL_SHA256[model]
            assert row["prompt_sha256_int64le"] == case["prompt_sha"] and row["cap"] == case["cap"]
            result_sha = digest(payload)
            assert result_sha == score["result_sha256"] == seal.get("sha256", seal.get("result_sha256"))
            assert score["gold_sha256"] == GOLD_SHA256 and score["scorer_sha256"] == SCORER_SHA256
            assert score.get("question_id", score.get("question")) == question and score["seed"] == seed
            assert type(score["correct"]) is bool
            ids = row["output_ids"]
            assert 0 < len(ids) <= case["cap"] and token_digest(ids) == row["token_sha256_int64le"]
            assert all(token not in END_TOKENS[model] for token in ids[:-1])
            assert row["engine_meta"]["spec_verify_ct"] > 0
            if model == "gdn":
                parent = Path(row["worker"])
                assert (parent / "exit.code").read_text().strip() == "0"
            else:
                parent = attempt / "formal"
                assert row["source_sha256"] == release and row["gpu"] == complete["gpu"]
            if parent not in parents:
                manifest = read(parent / "manifest.json")
                assert manifest["method"] == expected_method and manifest["protocol_sha256"] == PROTOCOL_SHA256[model]
                p = read(parent / "physical.json")
                physical_receipt(model, p)
                options = manifest["argv"]
                for flag, value in VERIFY_ARGS.items():
                    assert options[options.index(flag) + 1] == value
                determinism = "--enable-deterministic-inference" in options
                assert determinism == (model == "kda")
                parents[parent] = dict(gpu=manifest["gpu"], manifest_sha256=digest(parent / "manifest.json"),
                                       physical_sha256=digest(parent / "physical.json"),
                                       deterministic_inference=determinism, argv=options)
            assert parents[parent]["gpu"] == row["gpu"]
            rows.append(dict(question=question, seed=seed, arm="B", target_state=TARGET_STATE, correct=score["correct"],
                             end=row["end"], gpu=row["gpu"], result_sha256=result_sha,
                             validated_sha256=digest(case_path / "validated.json"), score_sha256=digest(case_path / "score.json"),
                             outputs_sha256=row["token_sha256_int64le"], **{
                                 "worker_manifest_sha256": parents[parent]["manifest_sha256"]}))
    save(output, dict(model=model, arm="B", target_state=TARGET_STATE, source_release_sha256=release,
                      protocol_sha256=PROTOCOL_SHA256[model], rows=rows, workers=list(parents.values())))
    print(f"{model}: verified {len(rows)} archived LeapQuant-B scores ({sum(row['correct'] for row in rows)} correct).", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("model", choices=("gdn", "kda"))
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.model, args.base, args.output)
