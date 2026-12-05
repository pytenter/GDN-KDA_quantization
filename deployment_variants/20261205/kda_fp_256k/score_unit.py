"""Verify the native FP trajectory and score a fresh CPU decode with Frozen V4."""
import importlib.util
import json
import os
from pathlib import Path
import sys

from transformers import AutoTokenizer

from control import ARM, BASE, GOLD, GPUS, HERE, REF, ROOT, SCORER, digest, freeze, read
from endpoint_protocol import ints_sha


def main(dest):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    slot = os.environ["FP_SLOT"]
    path = dest / "result.json"
    r = read(path)
    q, seed = r["question"], r["seed"]
    assert dest == ROOT / "slots" / slot / "endpoints" / q / str(seed)
    protocol_file = ROOT / "fp_protocol.json"
    protocol = read(protocol_file)
    case = protocol["cases"][q]
    assert [q, seed] in protocol["slots"][slot]
    assert r["method"] == ARM and r["scope"] == "formal" and r["gpu"] == GPUS[slot]
    assert r["state_dtype"] == "torch.float32" and r["quantized"] is False
    assert r["protocol_sha256"] == digest(protocol_file) and r["source_sha256"] == digest(HERE / "SHA256SUMS")
    assert r["qualification_sha256"] == digest(ROOT / "slots" / slot / "attempts" / r["attempt"] / "qualified.json")
    tokens, eos = r["output_ids"], protocol["sampler"]["EOS"]
    assert r["cap"] == case["cap"] and r["prompt_sha256_int64le"] == case["prompt_sha"]
    assert ints_sha(tokens) == r["token_sha256_int64le"] and len(tokens) == r["graph_replays"] + 1
    assert 0 < len(tokens) <= r["cap"]
    assert ((r["end"] == "eos" and r["native_finish"] == "FINISH_MATCHED_TOKEN" and tokens[-1] == eos and eos not in tokens[:-1])
            or (r["end"] == "length" and r["native_finish"] == "FINISH_LENGTH" and len(tokens) == r["cap"] and eos not in tokens))
    target = read(BASE / "ops/models-ready.json")["target"]
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=True)
    text = tok.decode(tokens, skip_special_tokens=True)
    assert text == r["raw_text"]
    script, gold = REF / "aime26_scorer_v4.py", REF / "manifests/aime26_frozen_source.jsonl"
    assert digest(script) == SCORER and digest(gold) == GOLD
    refs = {row["problem_id"]: row for row in map(json.loads, gold.read_text().splitlines())}
    spec = importlib.util.spec_from_file_location("frozen_v4", script)
    scorer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scorer
    spec.loader.exec_module(scorer)
    answer = scorer.extract_v4(text, termination_reason="length" if r["end"] == "length" else "stop",
                               problem_text=refs[q]["problem"])
    evidence = dict(method=ARM, question=q, seed=seed, gpu=GPUS[slot], tokens=len(tokens),
                    result_sha256=digest(path), token_sha256_int64le=ints_sha(tokens),
                    protocol_sha256=r["protocol_sha256"])
    freeze(dest / "validated.json", evidence)
    freeze(dest / "score.json", dict(**evidence, end=r["end"], correct=bool(scorer.compare_with_gold(answer, refs[q]["answer"])),
           answer=answer.normalized_value, abstained=answer.status == "ABSTAIN", scorer_sha256=SCORER, gold_sha256=GOLD))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
