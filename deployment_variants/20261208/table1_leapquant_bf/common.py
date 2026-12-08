"""Shared AIME26 inputs, GPU assignments and experiment receipt helpers."""

from array import array
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SOURCE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("RECURRENT_STUDY_ASSETS", "/srv/recurrent-assets"))
PYTHON = ASSETS / ".conda/envs/ling-sglang-aime26/bin/python"
SGLANG = ASSETS / "src/sglang-v0.5.19"
SGLANG_COMMIT = "0bcd822377da7b5718e674eaf9c870d349424dd1"
SCORER_ROOT = ASSETS / (
    "worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/"
    "experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1"
)
SCORER_SHA256 = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD_SHA256 = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
PROTOCOL_SHA256 = {
    "gdn": "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152",
    "kda": "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f",
}
MODEL_INDEX_SHA256 = {
    "gdn": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
    "kda": "84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9",
}
MODEL_CONFIG_SHA256 = {
    "gdn": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "kda": "9750d847957913f665a13c0b5a6537199e33c6f3ec970d9fcb55a0e5076d4012",
}
DRAFT_SHA256 = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
KDA_RELEASE_SHA256 = "76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8"
CONTEXT = {"gdn": 82432, "kda": 262144}
END_TOKENS = {"gdn": (248044, 248046), "kda": (156895,)}
QUESTIONS = tuple(f"aime26_{q:02}" for q in range(1, 31))
SEEDS = (1, 2, 3)
ARMS = ("B", "F")
BUDGET = 2048
TARGET_STATE = "LeapQuant rank-4 INT8 W16"
PERSISTENT_DTYPES = ["torch.int8", "torch.float32", "torch.float32", "torch.float16", "torch.float16"]
VERIFY_ARGS = {
    "--speculative-algorithm": "NEXTN",
    "--speculative-num-steps": "3",
    "--speculative-eagle-topk": "1",
    "--speculative-num-draft-tokens": "4",
    "--speculative-accept-threshold-single": "1.0",
    "--speculative-accept-threshold-acc": "1.0",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def token_digest(ids):
    values = array("q", ids)
    if __import__("sys").byteorder != "little":
        values.byteswap()
    return sha256(values.tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            json.dump(data, output, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def frozen_protocol(model, path):
    assert digest(path) == PROTOCOL_SHA256[model], path
    protocol = read(path)
    assert set(protocol["cases"]) == set(QUESTIONS)
    for question, row in protocol["cases"].items():
        assert row["id"] == question and token_digest(row["ids"]) == row["prompt_sha"]
        if model == "gdn":
            assert row["cap"] == 81920 and len(row["ids"]) + row["cap"] <= CONTEXT[model]
        else:
            assert len(row["ids"]) + row["cap"] + 512 == CONTEXT[model]
    return protocol


def settings(manifest, arm):
    assert manifest["target_state"] == TARGET_STATE and manifest["arm"] == arm
    assert manifest["draft_history"] == (BUDGET if arm == "F" else "full")
    options = manifest["argv"]
    for flag, value in VERIFY_ARGS.items():
        assert options[options.index(flag) + 1] == value
    for flag in ("--context-length", "--max-total-tokens"):
        assert int(options[options.index(flag) + 1]) == CONTEXT[manifest["model"]]


def physical_receipt(model, data):
    assert data["graph"] and data["window"] == 16 and data["leapquant_rank"] == 4
    assert data["basis"] == "native"
    if model == "gdn":
        assert data["speculative_stage_slots"] == 4 and not data["dense_state"] and len(data["layers"]) == 24
        for layer in data["layers"].values():
            fields = [layer[key] for key in ("codes", "sk", "sv", "u", "q")]
            assert [item["dtype"] for item in fields] == PERSISTENT_DTYPES
            assert all(item["shape"][-2:] == [4, 128] for item in fields[-2:])
    else:
        assert data["recurrent_layers"] == 18 and not data["native_dense"]
        assert data["checkpoint_dtypes"] == PERSISTENT_DTYPES
        assert data["allowed_prefix_lengths"] == [1, 2, 3, 4]
        assert data["target_split_kv_layers"] == [3, 7, 11, 15, 19, 23]


def case_dir(run, site, arm, question, seed):
    return run / "endpoints" / site / arm / question / str(seed)
