from pathlib import Path
import hashlib
import json
import os
import tempfile

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get("RECURRENT_STUDY_ASSETS", "/srv/recurrent-assets"))
EXP = HOME / "experiments"
OLD = EXP / "QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1"
ARCH = OLD / "releases/METADATA_FIX_V2"
QMODEL = HOME / "zypan_ling_dist/models/Qwen3.5-9B"
KMODEL = HOME / "models/Ling-3.0-tiny"
ANCHORS = (96, 160)
HORIZON = 256
FUTURE = 64
RANDOM_SEEDS = (11939, 23143, 38713)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, allow_nan=False, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def panel():
    p = ARCH / "inputs/CALIBRATION_RAW_TEXTS.jsonl"
    docs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    result = []
    for name, split, count in (("fit","TRAIN",4), ("tune","VALIDATION",2), ("holdout","HELDOUT",3)):
        group = sorted((d for d in docs if d["split"] == split), key=lambda d:d["raw_text_sha256"])
        if len(group) < count:
            raise ValueError(f"Missing {split} documents: {sorted({d['split'] for d in docs})}")
        for d in group[:count]:
            assert hashlib.sha256(d["raw_text"].encode()).hexdigest() == d["raw_text_sha256"]
            result.append(dict(role=name, id=d["document_id"], sha=d["raw_text_sha256"], text=d["raw_text"]))
    assert len({d["sha"] for d in result}) == len(result)
    return result
