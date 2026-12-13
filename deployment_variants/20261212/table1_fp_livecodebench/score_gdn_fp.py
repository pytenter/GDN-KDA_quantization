"""Use the existing isolated judge for the retained GDN FP32 LCB run."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import json
from pathlib import Path
from shlex import join
from subprocess import run
import sys


HERE = Path(__file__).resolve().parent
JUDGE_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"


def read(path):
    return json.loads(path.read_bytes())


def inventory(root, jobs):
    sys.path.insert(0, str(root / "judge" / "source"))
    from collect import verify_result
    from protocol import digest

    phase = read(root / "sites" / ("fp-only-gpu"+os.environ.get("TABLE1_GDN_GPU_INDEX","1")) / "status.json")
    assert (phase["task"], phase["mode"], phase["phase"]) == ("lcb", 1, "generation_closed")
    prepared = root / "data" / "gdn-lcb.json"
    cases = read(prepared)["cases"]
    assert len(cases) == len({case["id"] for case in cases}) == 182
    prepared_sha = digest(prepared)
    result = dict(generated=0, scored=0, correct=0, invalid=0, length=0, pending=[])
    for case in cases:
        path, record = verify_result(root, "gdn", "lcb", 1, case, prepared_sha)
        result["generated"] += 1
        result["length"] += record["stop"] == "length"
        result_sha = digest(path)
        receipt = path.with_name("score.json")
        if receipt.is_file():
            score = read(receipt)
            assert score["result_sha256"] == result_sha and type(score["correct"]) is bool
            assert score["status"] in ("scored", "invalid_model_answer")
            assert score["revision"] == JUDGE_REVISION and score["public_tests"] > 0 and score["hidden_tests"] > 0
            result["scored"] += 1
            result["correct"] += score["correct"]
            result["invalid"] += score["status"] == "invalid_model_answer"
        elif jobs:
            result["pending"].append(dict(model="gdn", configuration=1, site=record["site"],
                case=case["id"], question_id=case["question_id"], result_sha256=result_sha,
                final_answer=record["final_answer"]))
    print(json.dumps(result))


def call(peer, command, payload=None):
    ssh = ["ssh", "-T", "-S", peer["socket"], "-o", "ProxyCommand=false", "-o", "ControlMaster=no",
           "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
           "-p", str(peer["port"]), peer["host"], join(command)]
    result = run(ssh, input=payload, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"SSH or remote command exited {result.returncode}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def local(judge_socket):
    routes = read(HERE.parent / "ordinary3" / "scoring-routes.json")
    link = read(HERE / "gdn-fp-route.json")
    source = next(peer for peer in routes["sites"] if peer["model"] == "gdn"
                  and peer["host"] == link["host"] and peer["port"] == link["port"])
    source = dict(source, socket=link["socket"])
    judge_peer = dict(routes["judge"], socket=judge_socket)
    source_run = source["run"]
    judge_run = judge_peer["run"]

    def examine(operation):
        return call(source, ["env", "TABLE1_GDN_GPU_INDEX="+os.environ.get("TABLE1_GDN_GPU_INDEX","1"), "python3", "-B", "-", "--remote", source_run, operation], Path(__file__).read_text())

    initial = examine("pending")
    jobs = initial.pop("pending")
    assert initial["generated"] == initial["scored"] + len(jobs) == 182
    print("FP_LCB_START", json.dumps(dict(initial, pending=len(jobs))), flush=True)

    def evaluate(job):
        try:
            score = call(judge_peer, ["env", "CUDA_VISIBLE_DEVICES=", judge_peer["python"], "-B",
                                     f"{judge_run}/judge/source/judge.py", judge_run], json.dumps(job))
            assert score["result_sha256"] == job["result_sha256"] and score["revision"] == JUDGE_REVISION
            assert type(score["correct"]) is bool and score["status"] in ("scored", "invalid_model_answer")
            assert score["public_tests"] > 0 and score["hidden_tests"] > 0
            call(source, [source["python"], "-B", f"{source_run}/judge/source/collect.py",
                          "receive", source_run, "gdn", job["site"]], json.dumps(dict(job=job, score=score)))
            return job["case"], True
        except (AssertionError, OSError, RuntimeError, ValueError, KeyError) as error:
            return job["case"], type(error).__name__

    failures = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, (case, result) in enumerate(pool.map(evaluate, jobs), 1):
            if result is not True:
                failures[case] = result
            if index % 20 == 0 or index == len(jobs):
                print("FP_LCB_PROGRESS", index, len(jobs), "errors", len(failures), flush=True)
    final = examine("report")
    final.pop("pending")
    final.update(pass_at_1=final["correct"] / 182 if final["scored"] == 182 else None, failures=failures)
    tmp = HERE / ".gdn-fp-evaluation.json.tmp"
    tmp.write_text(json.dumps(final, indent=2) + "\n")
    tmp.replace(HERE / "gdn-fp-evaluation.json")
    print("FP_LCB_FINAL", json.dumps(final), flush=True)
    return final["scored"] == 182


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--remote", nargs=2)
    parser.add_argument("--judge-socket")
    opts = parser.parse_args()
    if opts.remote:
        path, operation = opts.remote
        assert operation in ("pending", "report")
        inventory(Path(path), operation == "pending")
    else:
        assert opts.judge_socket
        with (HERE / "fp-scoring.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sys.exit(0 if local(opts.judge_socket) else 1)
