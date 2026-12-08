"""Check the pinned Table 1 configuration and runner on one deployment host."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


MANIFEST = "TABLE1_CONFIG.lock.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def checked_file(base, name, expected):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, f"Invalid pinned path {name}")
    path = base / relative
    require(path.is_file() and digest(path) == expected, f"Frozen SHA mismatch {path}")
    return path


def verify(model, base, lock):
    expected, filename = lock.with_suffix(".sha256").read_text().split()
    require(filename == lock.name, "Freeze SHA file refers to a different manifest")
    data = lock.read_bytes()
    require(sha256(data).hexdigest() == expected, "Table 1 freeze digest differs")
    config = json.loads(data)
    require(config["schema_version"] == 1, "Unsupported Table 1 freeze schema")
    codec = config["target_codecs"]["leapquant_rank4_w16"]
    require((codec["rank"], codec["writeback_steps"], codec["basis"]) == (4, 16, "native"), "LeapQuant checkpoint definition changed")
    variants = [(v["id"], v["target_codec"], v["decode"]) for v in config["variants"]]
    require(variants == [
        (1, "native_fp32", "ordinary"),
        (2, "native_int8", "ordinary"),
        (3, "damp16", "ordinary"),
        (4, "leapquant_rank4_w16", "ordinary"),
        (5, "leapquant_rank4_w16", "nextn_full"),
        (6, "leapquant_rank4_w16", "nextn_target_guided_2048"),
    ], "Table 1 arm mapping changed")
    spec = config["decode"]["nextn"]
    guided = config["decode"]["nextn_target_guided_2048"]
    require((spec["steps"], spec["draft_top_k"], spec["verify_positions"], spec["target_history"]) == (3, 1, 4, "full"),
            "NEXTN verification protocol changed")
    require((guided["draft_history_budget"], guided["recent"], guided["selected_early"],
             guided["committed_tokens_per_refresh"]) == (2048, 1024, 1024, 128), "2K selection protocol changed")
    branch = config["models"][model]
    for path, checksum in branch["pinned_files_sha256"].items():
        checked_file(base, path, checksum)
    run = base / branch["run"]["relative_directory"]
    release = branch["run"]["source_release_sha256"]
    runner = run / "releases" / release
    sums = checked_file(runner, "SOURCE_SHA256SUMS", release)
    for line in sums.read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        checked_file(runner, path, checksum)
    plan = json.loads((run / "plan.json").read_bytes())
    require(plan["target_state"] == "LeapQuant rank-4 INT8 W16" and plan["draft_history"] == {"B": "full", "F": 2048},
            "The B/F launch plan points to a different target state or draft history")
    require(sorted(plan["slots"]) == branch["slots"], "The frozen site assignment changed")
    require(config["seeds"] == [1, 2, 3], "The frozen seed set changed")
    questions = [f"aime26_{index:02}" for index in range(1, 31)]
    for arm, seeds in (("B", [3]), ("F", config["seeds"])):
        actual = Counter(tuple(job) for site in plan["slots"].values() for job in site["jobs"][arm])
        require(actual == {(q, seed): 1 for q in questions for seed in seeds}, f"Unexpected question/seed matrix for {arm}")
    return dict(model=model, lock_sha256=expected, source_release=release,
                pinned_files=len(branch["pinned_files_sha256"]), target_state=plan["target_state"],
                run_directory=str(run), owner=str(runner / "owner.py"))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("model", choices=("gdn", "kda"))
    parser.add_argument("base", type=Path)
    parser.add_argument("--lock", type=Path, default=Path(__file__).resolve().with_name(MANIFEST))
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.base, args.lock), ensure_ascii=False, sort_keys=True))
