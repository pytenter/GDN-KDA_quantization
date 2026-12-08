"""Frozen input, endpoint checks and status for the GDN Table 1 continuation."""
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent.parent
PROTOCOL = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
SCORER = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
CAP, CONTEXT = 81920, 82432
STOPS = (248044, 248046)
SEEDS = (1, 2, 3)
QUESTIONS = tuple(f"aime26_{i:02}" for i in range(1, 31))
MODES = ("FP", "I8", "DAMP16", "LeapQuant", "NativeB", "NativeF2048")
DEVICES = tuple(os.environ.get("GDN_TABLE1_GPU_UUIDS", "").split(","))
TARGET_CONFIG = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
WEIGHT_INDEX = "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5"
SGLANG_COMMIT = "0bcd822377da7b5718e674eaf9c870d349424dd1"
PYTHON = (Path(os.environ.get("RECURRENT_STUDY_RUNTIME", "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26")) / "bin/python")
SGLANG = Path("/srv/recurrent-assets/src/sglang-v0.5.19")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        pending = Path(out.name)
        try:
            json.dump(data, out, sort_keys=True, ensure_ascii=False, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def tokens_hash(ids):
    a = array("q", ids)
    if sys.byteorder != "little":
        a.byteswap()
    return sha256(a.tobytes()).hexdigest()


def require_fields(actual, expected, path):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{path}: mismatched {key}")


def frozen_inputs():
    file = ROOT / "endpoint_protocol.json"
    assert digest(file) == PROTOCOL
    protocol = read(file)
    assert set(protocol["cases"]) == set(QUESTIONS)
    for question, case in protocol["cases"].items():
        assert case["id"] == question and case["cap"] == CAP
        assert tokens_hash(case["ids"]) == case["prompt_sha"] and len(case["ids"]) + CAP <= CONTEXT
    assert (protocol["sampler"]["temperature"], protocol["sampler"]["top_k"], protocol["sampler"]["top_p"],
            protocol["sampler"]["presence_penalty"]) == (1.0, 20, 0.95, 1.5)
    return protocol


def unit_path(mode, question, seed):
    return ROOT / "endpoints" / "formal" / question / str(seed) / mode


def verify_unit(path, case, method, seed, *, close=False):
    """Check raw IDs, the validation record and the FrozenV4 score. Close an interrupted score write if requested."""
    result_file = path / "result.json"
    validated_file = path / "validated.json"
    score_file = path / "score.json"
    output = read(result_file)
    identity = dict(model="gdn", method=method, scope="formal", seed=seed)
    require_fields(output, dict(**identity, question=case["id"], cap=CAP, protocol_sha256=PROTOCOL,
                               prompt_sha256_int64le=case["prompt_sha"], prompt_count=len(case["ids"])), result_file)
    ids = output["output_ids"]
    assert isinstance(ids, list) and 0 < len(ids) <= CAP and all(type(t) is int and t >= 0 for t in ids)
    output_sha = tokens_hash(ids)
    assert output["token_sha256_int64le"] == output_sha and tuple(sorted(output["stop_ids"])) == STOPS
    assert all(t not in STOPS for t in ids[:-1])
    finish = "eos" if ids[-1] in STOPS else "length"
    assert output["end"] == finish and (finish == "eos" or len(ids) == CAP)
    result_sha = digest(result_file)
    seal = dict(**identity, sample=case["id"], sha256=result_sha, protocol_sha256=PROTOCOL,
                token_count=len(ids), finish=finish)
    if close and not validated_file.exists():
        save(validated_file, seal)
    require_fields(read(validated_file), seal, validated_file)
    if close and not score_file.exists():
        subprocess.run(["bash", str(STUDY / "run.sh"), "gdn", "score", "--record", str(validated_file)],
                       cwd=STUDY, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
    score = read(score_file)
    require_fields(score, dict(**identity, question_id=case["id"], result_sha256=result_sha,
                              scorer_sha256=SCORER, gold_sha256=GOLD, input_sha256=case["prompt_sha"],
                              raw_token_sha256=output_sha, tokens=len(ids), cap=CAP, finish=finish,
                              truncated=finish == "length"), score_file)
    assert type(score["correct"]) is bool and type(score["abstained"]) is bool
    return dict(question=case["id"], seed=seed, mode=method, correct=score["correct"],
                finish=finish, output_tokens=len(ids), prompt_tokens=len(case["ids"]), input_sha256=case["prompt_sha"],
                output_sha256=output_sha, result_sha256=result_sha, validated_sha256=digest(validated_file),
                score_sha256=digest(score_file), gpu=output.get("gpu") or output.get("runtime", {}).get("gpu"),
                elapsed_seconds=output.get("elapsed_seconds"), source=str(path))


def checked_device(slot):
    import torch
    import sglang

    gpu = DEVICES[slot]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
    assert "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == gpu
    assert torch.cuda.get_device_capability() == (8, 9)
    assert torch.__version__ == "2.9.1+cu128" and sglang.__version__ == "0.5.19"
    assert Path(sglang.__file__).resolve().is_relative_to(SGLANG.resolve())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from study import QMODEL
    assert digest(QMODEL / "config.json") == TARGET_CONFIG
    assert digest(QMODEL / "model.safetensors.index.json") == WEIGHT_INDEX
    return gpu


def jobs_for(slot, mode):
    plan = read(ROOT / "plan.json")
    assert plan["protocol_sha256"] == PROTOCOL and plan["slots"][str(slot)]["gpu"] == DEVICES[slot]
    return plan["slots"][str(slot)]["jobs"][mode]
