"""Frozen single-seed GPQA Diamond / LiveCodeBench protocol."""
from array import array
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile


DATASETS = {
    "gpqa": dict(repo="Idavidrein/gpqa", revision="83022cefff930aea54f654c0b282e74b9eeda5c6",
                 subset="gpqa_diamond", split="train", size=198),
    "lcb": dict(repo="livecodebench/code_generation_lite", revision="0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
                release="release_v6", split="test", start="2025-01-01", end="2025-04-06", size=182),
}
NAMES = ("FP32-AR", "INT8-AR", "DAMP16-AR", "LQ-W16-AR", "LQ-W16-NEXTN-full", "LQ-W16-NEXTN-target-2048")
STOPS = {"gdn": (248044, 248046), "kda": (156895,)}
SEED = 1
TABLE_LOCK = "220cbdf45a81f2602a0e7e1a2af5247606bb0f456fbdd0c93b4aff9b02edee64"
RELEASES = {
    "gdn": ("gdn_table1_leapquant_bf_s123_20261208", "213efa92c7a9ca7fdd2b0d343dd5b3f58762a2593ad63b7055cfebad1109ec31"),
    "kda": ("ling_kda_256k_table1_leapquant_bf_s123_20261208", "9d11d563ed4ca58ec7006b5e96147e43a51742c19f83a75f49c444699f779aff"),
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    sha = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def save(path, obj, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write((json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
            if exclusive:
                try:
                    os.link(temp, path)
                except FileExistsError:
                    if path.read_bytes() != temp.read_bytes():
                        raise
            else:
                temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def token_hash(ids):
    payload = array("q", ids)
    if sys.byteorder != "little":
        payload.byteswap()
    return sha256(payload.tobytes()).hexdigest()


def sampling(model, task):
    coding = model == "gdn" and task == "lcb"
    return dict(temperature=0.6 if coding else 1.0, top_p=0.95, top_k=20, min_p=0.0,
                presence_penalty=1.5 if model == "gdn" and task == "gpqa" else 0.0,
                repetition_penalty=1.0)


def target_path(model, base):
    if model == "gdn":
        return Path(os.environ.get("GDN_MODEL_PATH", "/srv/recurrent-assets/models/Qwen3.5-9B"))
    return Path(read(base / "ops/models-ready.json")["target"])


def table_paths(model, base):
    name, release = RELEASES[model]
    table = base / "run" / name
    return table, table / "releases" / release, table / "frozen_configs" / TABLE_LOCK


def slot_cases(model, site, cases):
    sites = ("0", "1") if model == "gdn" else ("a", "b", "c")
    return cases[sites.index(site)::len(sites)]


def final_text(text):
    # Both official thinking templates open the reasoning section in the prompt.
    _, closed, final = text.rpartition("</think>")
    return final.strip() if closed else ""


def gpqa_answer(final):
    # The instruction asks for a final letter on its own line. Also accept
    # common explicit final-answer and math formatting without scanning reasoning.
    lines = [line.strip() for line in final.splitlines() if line.strip()]
    for line in reversed(lines[-2:]):
        line = line.replace("**", "").replace("`", "").strip()
        found = re.fullmatch(r"(?:(?:The\s+)?(?:Final\s+)?(?:Answer|Choice)(?:\s+is)?\s*[:=]?\s*)?"
                             r"(?:\$?\\boxed\{\s*([A-D])\s*\}\$?|\(?([A-D])\)?)[.!]?",
                             line, re.IGNORECASE)
        if found:
            return (found.group(1) or found.group(2)).upper()
    return None
