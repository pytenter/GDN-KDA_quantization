"""Judge one code completion with LiveCodeBench's official scorer in bwrap."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import resource
import subprocess
from tempfile import TemporaryFile

from protocol import digest, read, save, utc


JUDGE_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
RUNTIME = Path(os.environ.get("RECURRENT_STUDY_RUNTIME", "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26"))
SOURCE = Path(__file__).resolve().parent


def child_limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))


def judge(root, problem, final, *, probe=False):
    official = root / "judge" / "official"
    assert (official / "REVISION").read_text().strip() == JUDGE_REVISION
    cmd = [
        "/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--unshare-uts",
        "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp",
        "--ro-bind", str(RUNTIME / "lib"), "/runtime/lib",
        "--ro-bind", str((RUNTIME / "bin/python").resolve()), "/runtime/bin/python3.11",
        "--ro-bind", str(official / "lcb_runner"), "/judge/lcb_runner",
        "--ro-bind", str(SOURCE / "lcb_sandbox_worker.py"), "/judge/evaluate.py",
        "--chdir", "/tmp", "--", "/runtime/bin/python3.11", "-B", "/judge/evaluate.py",
    ]
    env = dict(PATH="/usr/bin:/bin", HOME="/tmp", TMPDIR="/tmp", PYTHONPATH="/judge", CUDA_VISIBLE_DEVICES="",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", LC_ALL="C.UTF-8")
    data = json.dumps(dict(problem=problem, final_answer=final, probe=probe)).encode()
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        child = subprocess.run(cmd, input=data, stdout=stdout, stderr=stderr, env=env, preexec_fn=child_limits)
        stdout.seek(0)
        stderr.seek(0)
        if child.returncode:
            raise RuntimeError(f"Official isolated judge exit {child.returncode}: {stderr.read(4096).decode(errors='replace')}")
        lines = stdout.read().splitlines()
        result = json.loads(lines[-1])
    assert result["status"] in ("scored", "invalid_model_answer", "judge_error")
    assert result["public_tests"] and result["hidden_tests"]
    return dict(result, revision=JUDGE_REVISION)


def self_test(root):
    problem = dict(question_title="Sandbox self test", question_content="Double the input.",
                   platform="leetcode", question_id="isolation-probe", contest_id="fixture",
                   contest_date="2025-01-01T00:00:00", starter_code="", difficulty="easy",
                   public_test_cases=json.dumps([dict(input="3", output="6", testtype="stdin")]),
                   private_test_cases=json.dumps([dict(input="7", output="14", testtype="stdin")]),
                   metadata="{}")
    fence = chr(96) * 3
    good = judge(root, problem, f"{fence}python\nprint(2 * int(input()))\n{fence}", probe=True)
    bad = judge(root, problem, f"{fence}python\nprint(6)\n{fence}", probe=True)
    assert good["correct"] is True and bad["correct"] is False
    save(root / "judge" / "isolation-verified.json",
         dict(known_good=good, public_only_wrong=bad, network_interfaces=["lo"],
              dataset_or_project_mounts=False, gpu_visible=False, caps_effective=0, verified=utc()))
    print("Official LiveCodeBench judge passed the positive and hidden-test negative isolation probes.", flush=True)


def score(root, job):
    assert (root / "judge" / "isolation-verified.json").is_file()
    case = job["case"]
    assert re.fullmatch(r"lcb_\d{3}", case) and len(job["result_sha256"]) == 64
    path = root / "data" / "lcb-tests" / (case + ".json")
    problem = read(path)
    assert problem["question_id"] == job["question_id"]
    result = judge(root, problem, job["final_answer"])
    return dict(**result, result_sha256=job["result_sha256"], test_data_sha256=digest(path))


def main():
    parser = ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.run)
    else:
        import sys

        print(json.dumps(score(args.run, json.load(sys.stdin)), allow_nan=False))


if __name__ == "__main__":
    main()
