"""Frozen input and result validation shared by the 128K budget workers."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from official_metric import string_match_all

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (2048, 1024, 4096, 8192)
POLICIES = ("D", "F")
MODELS = ("gdn", "kda")
CAPACITY = 131072
CAP = 128
CORE = dict(temperature=0, top_k=1, top_p=1.0, sampling_seed=1,
            ignore_eos=False, no_stop_trim=True)
UPSTREAM = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
SCORE_SHA = "6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f"


def load(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        __import__("os").fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save(path, value):
    atomic(path, json_bytes(value))


def token_hash(ids):
    assert sys.byteorder == "little" and array("I").itemsize == 4
    return sha256(array("I", ids).tobytes()).hexdigest()


def dataset(model):
    home = ROOT / "inputs" / model
    doc = load(home / "manifest.json")
    assert (doc["task"], doc["upstream_commit"], doc["data_seed"], doc["length_limit"]) == (
        "niah_multivalue", UPSTREAM, 42, CAPACITY)
    cases = {row["id"]: row for row in doc["cases"]}
    assert set(cases) == {f"ruler-{i:03}" for i in range(100)}
    for row in cases.values():
        assert len(set(row["outputs"])) == 4
        assert set(row["outputs"]) == set(row["evidence"])
        assert row["length"] + CAP <= CAPACITY
        assert row["length"] >= CAPACITY - CAP - 128
        assert all(0 <= x["tokens"][0] < x["tokens"][1] <= row["length"] for x in row["evidence"].values())
    return home, doc, cases


def input_ids(home, case):
    raw = (home / (case["id"] + ".u32")).read_bytes()
    assert sha256(raw).hexdigest() == case["prompt_sha256_uint32le"]
    ids = array("I", raw)
    assert sys.byteorder == "little" and len(ids) == case["length"]
    return list(ids)


def seal_score(answer, values):
    assert hash_file(ROOT / "source" / "official_metric.py") == SCORE_SHA
    prediction = re.sub(r"[\x00-\x1f]", "\n", answer.strip()).strip()
    hits = [value for value in values if value.lower() in prediction.lower()]
    recall = string_match_all([prediction], [values])
    assert recall == 25 * len(hits)
    return dict(recall_percent=recall, hits=hits, all_four=len(hits) == 4)


def case_path(model, budget, policy, ident):
    return ROOT / "cases" / model / str(budget) / policy / ident


def validate(path, model, budget, policy, case, protocol, gpu):
    row = load(path)
    assert (row["model"], row["budget"], row["policy"], row["id"]) == (model, budget, policy, case["id"])
    assert row["protocol_sha256"] == protocol
    assert row["origin"] == "new" and row["gpu_uuid"] == gpu
    assert row["prompt_sha256"] == case["prompt_sha256_uint32le"] and row["prompt_tokens"] == case["length"]
    ids = row["output_ids"]
    assert row["output_sha256"] == token_hash(ids) and 0 < len(ids) <= CAP and row["output_tokens"] == len(ids)
    assert row["rounds"] > 0 and row["proposed"] == 3 * row["rounds"]
    assert 0 <= row["accepted"] <= row["proposed"] and row["committed_in_decode"] == len(ids)-1
    assert row["refresh"]["initial"] == 1 and row["refresh"]["decode"] >= 0
    assert row["stop_reason"] in ("stop", "length")
    assert row["stop_reason"] != "length" or len(ids) == CAP
    assert all(row["score"][key] == value for key, value in seal_score(row["answer"], case["outputs"]).items())
    attempt = ROOT / row["attempt"]
    assert hash_file(attempt / "manifest.json") == row["attempt_manifest_sha256"]
    assert hash_file(attempt / "verified.json") == row["verified_sha256"]
    return row


def conformance_rounds(events, rounds, prompt_tokens, output_tokens):
    """A generation refresh is effective only when later draft rounds are witnessed."""
    decode = [item for item in events if item["phase"] == "decode"]
    if not decode:
        return 0, 0
    first = decode[0]
    # Engines may expose the exact verify-round offset. Otherwise, the event's
    # committed history bounds the number of remaining rounds (1–4 tokens sent
    # per round). A history of prompt_tokens - 1 means zero generated tokens.
    exact = first.get("rounds_before")
    if exact is not None:
        assert 0 <= exact <= rounds
        return rounds - exact, rounds - exact
    remaining = max(0, output_tokens - (first["history"] - prompt_tokens + 1))
    return (remaining + 3) // 4, min(remaining, rounds)
