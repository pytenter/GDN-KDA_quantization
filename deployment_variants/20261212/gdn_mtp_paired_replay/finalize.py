"""Wait for the detached worker and close out its validated replay artifacts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import sleep

from prepare import DATASETS, file_hash, read
from report import render
from summarize import summarize


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data,indent=2)+"\n")
    temporary.replace(path)


def main(root, session):
    ops = root/"ops"
    exit_path = ops/"formal.exit"
    print("Waiting for the existing replay worker",session,flush=True)
    while not (exit_path.is_file() and (ops/"formal.end").is_file()):
        owner = subprocess.run(["tmux","has-session","-t",f"={session}"],capture_output=True)
        if owner.returncode:
            if not exit_path.is_file():
                raise RuntimeError("the replay worker ended without an exit receipt")
            sleep(2)
            if not (ops/"formal.end").is_file():
                raise RuntimeError("the replay exit receipt lacks the end record")
            break
        sleep(5)

    code = int(exit_path.read_text())
    plan = read(root/"plan.json")
    run = root/"results/formal"
    out = root/"analysis-formal"
    subprocess.run(["sha256sum","-c","ops/formal-sources.sha256","ops/post-sources.sha256"],
                   cwd=root,check=True)
    result = summarize(plan,run,out)
    render(root,"formal")
    expected = sum(len(x["samples"]) for x in plan["prompts"])
    timings = expected*len(plan["draft_depths"])*plan["repeats"]
    passed = (
        code == 0 and (run/"complete.json").exists() and read(run/"complete.json")["passed"]
        and result["timings"] == timings and result["positions"] == expected
        and result["prompts"] == len(plan["prompts"])
    )
    if passed:
        graphs = read(run/"graphs.json")
        assert graphs["target_widths"] == graphs["draft_extend_widths"] == [4,5,6,7,8]
        assert graphs["long_warm_groups"] == sorted(DATASETS)
    files = sorted(p for p in out.iterdir() if p.is_file())
    (ops/"analysis.sha256").write_text(
        "".join(f"{file_hash(p)}  {p.relative_to(root)}\n" for p in files)
    )
    write_json(ops/"final-verification.json", dict(
        passed=passed,utc=datetime.now(timezone.utc).isoformat(),worker_exit=code,
        prompts=result["prompts"],positions=result["positions"],timings=result["timings"],
        expected_positions=expected,expected_timings=timings,
        report=str(out/"report.md"),summary_sha256=file_hash(out/"summary.json"),
    ))
    print("PAIRED_FINAL",passed,result["prompts"],result["positions"],result["timings"],flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--worker-session",required=True)
    args = p.parse_args()
    main(args.root.resolve(),args.worker_session)
