"""Return validated rental requests, independently score on Ling and track the exact 540-key union."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from canon_panel import (CENTRAL, CONTROL, LEGACY, OLD_HASH, SLOTS, checked_score, cpu_score, formal,
                         ints_sha, is_legacy, lock, now, pairs, panel, question, read, relative, sha, write)

OPS = CENTRAL / "ops"
INCOMING = CENTRAL / "incoming"
PUBLIC = ("start.json", "result.json", "validated.json", "score.json")


def verify(unit, n, seed, method, protocol_sha, case, device, lineage=None):
    score = checked_score(unit, n, seed, method, protocol_sha, case)
    result = read(unit / "result.json")
    start = read(unit / "start.json")
    assert all(result[k] == v for k, v in start.items() if k != "start_utc")
    runtime = result["runtime"]
    assert runtime["gpu"] == device["uuid"]
    if lineage is not None:
        assert runtime == lineage and runtime["backend_id"] == device["backend_id"]
    assert (result["model"], result["scope"], result["method"], result["seed"], result["question"],
            result["protocol_sha256"]) == ("kda", "formal", method, seed, question(n), protocol_sha)
    assert result["prompt_sha256_int64le"] == case["prompt_sha"] and result["prompt_count"] == len(case["ids"])
    ids = result["output_ids"]
    assert len(ids) == score["tokens"] == result["writes_per_layer"] and result["next_reads_per_layer"] == len(ids)-1
    assert 0 < len(ids) <= case["cap"] == result["cap"] and result["stop_ids"] == [156895]
    assert result["end"] == score["finish"] == ("eos" if ids[-1] == 156895 else "length")
    assert 156895 not in ids[:-1] and (result["end"] == "eos" or len(ids) == case["cap"])
    assert ints_sha(ids) == result["token_sha256_int64le"] == score["raw_token_sha256"]
    assert sha(unit / "result.json") == score["result_sha256"]
    return {"question": question(n), "seed": seed, "method": method, "correct": score["correct"],
            "answer": score["answer"], "tokens": len(ids), "finish": score["finish"],
            "protocol_sha256": protocol_sha, "result_sha256": score["result_sha256"],
            "raw_token_sha256": score["raw_token_sha256"], "score_sha256": sha(unit / "score.json"),
            "uuid": runtime["gpu"], "backend_id": runtime.get("backend_id"), "directory": str(unit)}


def sources(plan):
    runtimes = {}
    for slot in SLOTS:
        qual = (LEGACY / "run/kda_cuda_graph/qualification" if slot == "origin"
                else CONTROL / "incoming/graph_qualification" / slot)
        p = qual / "runtime.json"
        assert sha(p) == plan["devices"][slot]["runtime_sha256"]
        runtimes[slot] = read(p)
    return runtimes


def fetch():
    INCOMING.mkdir(exist_ok=True)
    command = ["rsync", "-rt", "--delay-updates", "--timeout=180", "-e", str(CONTROL / "transport_keys/ssh-transfer"),
               "kda-rental.example.invalid:out/canonical60/", str(INCOMING) + "/"]
    return subprocess.run(command).returncode


def import_rental(plan, protocol, runtimes):
    for slot in ("slot0", "slot1"):
        for n, seed in pairs(plan, slot):
            case = protocol["cases"][question(n)]
            for method in plan["methods"]:
                rel = relative(n, seed, method)
                src, dst = INCOMING / slot / "formal" / rel, formal(CENTRAL) / rel
                if dst.exists():
                    assert (dst / "rental_provenance.json").is_file(), dst
                    continue
                if not all((src / name).is_file() for name in PUBLIC):
                    continue
                verify(src, n, seed, method, plan["protocol_sha256"], case, plan["devices"][slot], runtimes[slot])
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=OPS) as tmp:
                    stage = Path(tmp) / "unit"
                    stage.mkdir()
                    for name in (*PUBLIC[:-1], "progress.json"):
                        if (src / name).exists():
                            shutil.copy2(src / name, stage / name)
                    cpu_score(CENTRAL, stage / "validated.json")
                    assert sha(stage / "score.json") == sha(src / "score.json")
                    write(stage / "rental_provenance.json", dict(slot=slot, uuid=plan["devices"][slot]["uuid"],
                          source_protocol_sha256=plan["protocol_sha256"], independent_cpu_score_sha256=sha(stage / "score.json"),
                          files={f: sha(src / f) for f in PUBLIC}), frozen=True)
                    stage.rename(dst)


def update(plan, protocol, runtimes, verified, transport):
    by_method = {m: {str(seed): {"correct": 0, "scored": 0} for seed in plan["seeds"]} for m in plan["methods"]}
    rows = []
    old_count = 0
    keysets = {False: set(), True: set()}
    for slot in SLOTS:
        for n in plan["questions"][slot]:
            case = protocol["cases"][question(n)]
            for seed in plan["seeds"]:
                old = is_legacy(n, seed)
                location = formal(LEGACY if old else CENTRAL)
                stamp = OLD_HASH if old else plan["protocol_sha256"]
                for method in plan["methods"]:
                    rel = relative(n, seed, method)
                    keysets[old].add(rel)
                    unit = location / rel
                    if not (unit / "score.json").exists():
                        continue
                    # Atomic score publication ends a trial. Revalidate if any evidence file changes.
                    signature = tuple((t.st_ino, t.st_size, t.st_mtime_ns) for t in ((unit / f).stat() for f in PUBLIC))
                    if unit not in verified or verified[unit][0] != signature:
                        row = verify(unit, n, seed, method, stamp, case, plan["devices"][slot], None if old else runtimes[slot])
                        if not old and slot != "origin":
                            assert read(unit / "rental_provenance.json")["independent_cpu_score_sha256"] == row["score_sha256"]
                        verified[unit] = (signature, row)
                    row = verified[unit][1]
                    rows.append(row)
                    bucket = by_method[method][str(seed)]
                    bucket["scored"] += 1
                    bucket["correct"] += int(row["correct"])
                    old_count += int(old)
    for old, root in ((True, LEGACY), (False, CENTRAL)):
        unexpected = [str(p) for p in formal(root).glob("*/*/*/score.json")
                      if p.parent.relative_to(formal(root)) not in keysets[old]]
        assert not unexpected, unexpected
    status = dict(utc=now(), total=540, scored=len(rows), legacy_scored=old_count, extension_scored=len(rows)-old_count,
                  original_total=180, additional_total=360, pending_or_in_progress=540-len(rows), by_method_and_seed=by_method,
                  transport=transport, protocol_sha256=plan["protocol_sha256"], original_protocol_sha256=OLD_HASH)
    write(CENTRAL / "status.json", status)
    return status, rows


def serve():
    OPS.mkdir(parents=True, exist_ok=True)
    plan, protocol = panel("origin")
    runtime = sources(plan)
    verified = {}
    with (OPS / "collector.lock").open("a+") as guard:
        lock(guard)
        while True:
            rc = fetch()
            if rc == 0:
                import_rental(plan, protocol, runtime)
            state, rows = update(plan, protocol, runtime, verified, "ok" if rc == 0 else f"rsync exit {rc}, retrying")
            receipts = [OPS / "finished.json", *(INCOMING / slot / "finished.json" for slot in SLOTS[1:])]
            if state["scored"] == 540 and rc == 0 and all(p.exists() for p in receipts):
                for slot, path in zip(SLOTS, receipts):
                    done = read(path)
                    assert done["requests"] == len(pairs(plan, slot))*len(plan["methods"])
                    assert done["plan_sha256"] == sha(CENTRAL / "assignment.json")
                assert state["legacy_scored"] == 180 and state["extension_scored"] == 360
                # Give each problem equal weight. Each has exactly one observation at each seed for every method.
                methods = {}
                for m in plan["methods"]:
                    per_question = {question(n): {str(row["seed"]): row["correct"] for row in rows
                                    if row["method"] == m and row["question"] == question(n)} for n in range(1, 31)}
                    assert all(set(d) == {"1", "2"} for d in per_question.values())
                    hits = sum(sum(d.values()) for d in per_question.values())
                    methods[m] = dict(correct=hits, scored=60, accuracy=hits/60, per_question=per_question)
                out = CENTRAL / "sample_index.json"
                write(out, sorted(rows, key=lambda x: (x["question"], x["seed"], x["method"])), frozen=True)
                write(CENTRAL / "complete.json", dict(methods=methods, total=540, requests_sha256=sha(out),
                      assignment_sha256=sha(CENTRAL / "assignment.json")), frozen=True)
                return
            time.sleep(45)


if __name__ == "__main__":
    try:
        serve()
    except BlockingIOError:
        raise
    except Exception as exc:
        write(OPS / "collector_incident.json", dict(utc=now(), error=repr(exc)))
        raise

