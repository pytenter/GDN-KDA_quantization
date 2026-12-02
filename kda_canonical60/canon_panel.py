"""The expanded KDA study. Existing requests keep their original protocol and location."""
import array
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
EXPERIMENT = Path("/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128")
RENTAL = Path("/srv/recurrent-rental/kda-176k-20261201")
CONTROL = EXPERIMENT / "run/kda_rental_20261201"
LEGACY = EXPERIMENT / "cohorts/kda_176k"
CENTRAL = EXPERIMENT / "cohorts/kda_176k_canonical60"
OLD_HASH = "a8aa9173384e41c0ebff7901aa633f34a37f309fc24eeba95dfebe0bd8903665"
GDN_HASH = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
CANON_HASH = "71ccab953e075cc166e979d079443faac13aad118a103fdaa648e190d1652fd1"
GOLD_HASH = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
SCORER_HASH = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
SLOTS = ("origin", "slot0", "slot1")
CPU_FILES = ("study.py", "score.py", "endpoint_protocol.py", "run.sh")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ints_sha(ids):
    buf = array.array("q", ids)
    if sys.byteorder != "little":
        buf.byteswap()
    return hashlib.sha256(buf.tobytes()).hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(path, obj, *, frozen=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            if frozen:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    assert path.read_bytes() == raw, f"existing frozen file differs: {path}"
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def lock(file, blocking=False):
    flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    fcntl.flock(file, flags)


def parent(slot):
    assert slot in SLOTS
    return LEGACY if slot == "origin" else RENTAL / slot


def workspace(slot):
    return CENTRAL if slot == "origin" else RENTAL / "canonical60" / slot


def original_assignment(slot):
    return (CONTROL if slot == "origin" else RENTAL / "transport/control") / "assignment.json"


def graph_dir(slot):
    return (CONTROL if slot == "origin" else RENTAL / "ops") / "kda_cuda_graph"


def formal(root):
    return root / "run/kda/endpoints/formal"


def question(n):
    return f"aime26_{n:02d}"


def is_legacy(n, seed):
    return n >= 11 and seed == 1


def pairs(plan, slot):
    return [(q, seed) for seed in plan["seeds"] for q in plan["questions"][slot] if not is_legacy(q, seed)]


def relative(n, seed, method):
    return Path(question(n)) / str(seed) / method


def panel(slot):
    root = workspace(slot)
    plan = read(root / "assignment.json")
    protocol_path = root / "run/kda/endpoint_protocol.json"
    assert sha(protocol_path) == plan["protocol_sha256"]
    assert sha(original_assignment(slot)) == plan["original_assignment_sha256"]
    assert sha(parent(slot) / "run/kda/endpoint_protocol.json") == plan["original_protocol_sha256"] == OLD_HASH
    return plan, read(protocol_path)


def cpu_score(root, seal):
    import subprocess
    subprocess.run(["bash", str(root / "run.sh"), "kda", "score", "--record", str(seal)],
                   cwd=root, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def checked_score(unit, n, seed, method, protocol_sha, row):
    valid, score = read(unit / "validated.json"), read(unit / "score.json")
    key = question(n)
    assert (valid["model"], valid["sample"], valid["method"], valid["seed"], valid["scope"],
            valid["protocol_sha256"]) == ("kda", key, method, seed, "formal", protocol_sha)
    assert (score["model"], score["question_id"], score["method"], score["seed"], score["scope"],
            score["input_sha256"], score["cap"]) == ("kda", key, method, seed, "formal", row["prompt_sha"], row["cap"])
    assert score["result_sha256"] == valid["sha256"] and (unit / "result.json").is_file()
    assert (score["tokens"], score["finish"]) == (valid["token_count"], valid["finish"])
    assert score["scorer_sha256"] == SCORER_HASH and score["gold_sha256"] == GOLD_HASH
    assert isinstance(score["correct"], bool)
    return score

