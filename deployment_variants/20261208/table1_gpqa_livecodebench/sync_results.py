"""Join private GPU receipts and send only finished code to the isolated CPU judge."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time

from collect import summarize
from protocol import read, save, utc


def call(peer, path, args, data=None):
    remote = shlex.join([peer["python"], "-B", path, *args])
    ssh = ["ssh", "-S", peer["socket"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", "-p", str(peer["port"]), peer["host"], remote]
    result = subprocess.run(ssh, text=True, input=json.dumps(data) if data is not None else None,
                            capture_output=True)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {result.stderr[-4000:]}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def collect_call(peer, operation, data=None):
    return call(peer, peer["run"] + "/judge/source/collect.py",
                [operation, peer["run"], peer["model"], peer["site"]], data)


def run_iteration(inventory, output, attempts):
    peers, judge = inventory["sites"], inventory["judge"]
    errors, all_rows, status = [], [], {}
    jobs = []
    for peer in peers:
        try:
            for job in collect_call(peer, "pending"):
                key = f"{peer['model']}/{job['configuration']}/{job['case']}/{job['result_sha256']}"
                if attempts.get(key, 0) < 3:
                    jobs.append((peer, key, job))
        except Exception as exc:
            errors.append(dict(site=peer["site"], phase="list_unscored", cause=str(exc)))

    def evaluate(item):
        peer, key, job = item
        try:
            score = call(judge, judge["run"] + "/judge/source/judge.py", [judge["run"]], job)
            if score["correct"] is None:
                raise RuntimeError(json.dumps(score))
            collect_call(peer, "receive", dict(job=job, score=score))
            return None
        except Exception as exc:
            return dict(site=peer["site"], phase="judge", key=key, cause=str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for error in pool.map(evaluate, jobs):
            if error:
                key = error["key"]
                attempts[key] = attempts.get(key, 0) + 1
                errors.append(error)
    for peer in peers:
        try:
            view = collect_call(peer, "rows")
            all_rows.extend(view["rows"])
            status[f"{peer['model']}/{peer['site']}"] = view["status"]
        except Exception as exc:
            errors.append(dict(site=peer["site"], phase="collect", cause=str(exc)))
    save(output / "judge-retry-counts.json", attempts)
    if errors:
        event = utc().replace(":", "").replace("+", "_")
        save(output / "errors" / f"{event}.json", errors)
    models = sorted({peer["model"] for peer in peers})
    scored = summarize(output, all_rows, models, status)
    print(f"{utc()} scored={scored}/{len(models)*2280} pending_judge={len(jobs)} errors={len(errors)}", flush=True)
    return scored == len(models)*2280 and not errors


def main():
    parser = ArgumentParser()
    parser.add_argument("inventory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    retry = args.out / "judge-retry-counts.json"
    attempts = read(retry) if retry.is_file() else {}
    while True:
        all_closed = run_iteration(read(args.inventory), args.out, attempts)
        if args.once or all_closed:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
