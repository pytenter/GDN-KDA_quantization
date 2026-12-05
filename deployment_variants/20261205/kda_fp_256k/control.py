"""Freeze the FP control against the actual per-card LeapQuant assignment."""
import hashlib
import json
import os
from pathlib import Path


BASE = Path("/srv/recurrent-rental/ling-kda-20261204")
PARENT = BASE / "leapquant-w16-256k-20261204"
ROOT = BASE / "fp-state-256k-canonical60-20261204"
HERE = Path(__file__).resolve().parent
ARM = "Ling_FP_STATE_256K_matched"
PAIRED_PROTOCOL = "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f"
PAIRED_PLAN = "9e14a6ce71a34206242474487baa65d8c267c7cc07803f393858b4735c5d8de5"
MODEL_INDEX = "84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9"
MODEL_CONFIG = "9750d847957913f665a13c0b5a6537199e33c6f3ec970d9fcb55a0e5076d4012"
GOLD = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
SCORER = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
REF = Path("/srv/recurrent-assets/worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1")
GPUS = {
    "a": os.environ.get("GDN_KDA_GPU_RENTAL_A", "<RENTAL_A>"),
    "b": os.environ.get("GDN_KDA_GPU_RENTAL_B", "<RENTAL_B>"),
    "c": os.environ.get("GDN_KDA_GPU_RENTAL_C", "<RENTAL_C>"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def inputs():
    source = PARENT / "native_256k_protocol.json"
    assignment = PARENT / "plan.json"
    assert digest(source) == PAIRED_PROTOCOL and digest(assignment) == PAIRED_PLAN
    parent, plan = read(source), read(assignment)
    assert parent["context_length"] == 262144 and parent["reserve_tokens"] == 512
    assert parent["formal_seeds"] == [1, 2] and parent["sampler"]["EOS"] == 156895
    cases = parent["cases"]
    expected = {(f"aime26_{n:02d}", s) for n in range(1, 31) for s in (1, 2)}
    owned = [tuple(job) for group in plan["slots"].values() for job in group]
    assert set(owned) == expected and len(owned) == len(expected)
    assert all(len(plan["slots"][s]) == 20 for s in GPUS)
    for row in cases.values():
        assert row["cap"] + len(row["ids"]) + 512 == 262144
    return dict(arm=ARM, model="inclusionAI/Ling-3.0-tiny", model_index=MODEL_INDEX,
                target_weights="bfloat16", recurrent_state="native FP32", basis="identity",
                protected_channels=0, speculative=False, quantized=False,
                context_length=262144, reserve_tokens=512, seeds=[1, 2],
                paired_protocol_sha256=PAIRED_PROTOCOL, paired_plan_sha256=PAIRED_PLAN,
                gpu_uuids=GPUS, slots=plan["slots"], sampler=parent["sampler"], cases=cases)


def freeze(path, data):
    import tempfile
    payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise RuntimeError(f"Existing artifact differs: {path}")
        finally:
            temp.unlink(missing_ok=True)


def preflight(slot):
    from transformers import AutoTokenizer
    from endpoint_protocol import ints_sha
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    protocol = inputs()
    ready = read(BASE / "ops/models-ready.json")
    assert ready["slot"] == slot and ready["gpu"] == GPUS[slot]
    model = Path(ready["target"])
    assert digest(model / "config.json") == MODEL_CONFIG
    assert digest(model / "model.safetensors.index.json") == MODEL_INDEX
    data = REF / "manifests/aime26_frozen_source.jsonl"
    assert digest(data) == GOLD and digest(REF / "aime26_scorer_v4.py") == SCORER
    refs = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(refs) == len({r["problem_id"] for r in refs}) == 30
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    for ref in refs:
        row = protocol["cases"][ref["problem_id"]]
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": ref["problem"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        assert prompt == row["prompt"] and ids == row["ids"] and ints_sha(ids) == row["prompt_sha"]
    freeze(ROOT / "fp_protocol.json", protocol)
    freeze(ROOT / "slots" / slot / "preflight.json",
           dict(gpu=GPUS[slot], prompts=30, assignments=20, scorer=SCORER, gold=GOLD,
                protocol_sha256=digest(ROOT / "fp_protocol.json"), model_index=MODEL_INDEX))


if __name__ == "__main__":
    import sys
    preflight(sys.argv[1])
