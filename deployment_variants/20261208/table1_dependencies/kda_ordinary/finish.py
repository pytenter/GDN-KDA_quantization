"""Collect independently sealed site scores for the four-arm, three-seed run."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import csv
import json
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
MODES = ("fp", "r128", "damp16", "leap")
REMOTE_PYTHON = "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python"
JOB_STATUS = """
from pathlib import Path
import json
root=Path(".")
status={}
for pointer in sorted((root/"attempts").glob("*.current")):
    path=Path(pointer.read_text().strip())
    current=path/"current.json"
    complete=path/"complete.json"
    rc=path/"exit.code"
    active=json.loads(current.read_bytes()) if current.is_file() and not rc.is_file() else None
    if active is not None:
        mode,q,seed=active["config"],active["question"],active["seed"]
        unit=root/"endpoints"/"round1"/slot/mode/q/str(seed)
        p=unit/"progress.json"
        if p.is_file():
            active["progress"]=json.loads(p.read_bytes())
    status[pointer.stem]=dict(active=active,qualified=(path/"qualified.json").is_file(),
                             scored=json.loads(complete.read_bytes())["scored"] if complete.is_file() else None,
                             exit=int(rc.read_text()) if rc.is_file() else None)
owner=root/"round1.exit"
print(json.dumps(dict(slot=slot,owner_exit=int(owner.read_text()) if owner.is_file() else None,attempts=status,
    scored_files=sum(1 for f in (root/"endpoints").glob("round1/*/*/*/*/score.json")))))
"""


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def remote(site, command):
    code = "cd " + shlex.quote(site["run"]) + " && " + command
    result = subprocess.run(site["ssh"] + [code], capture_output=True, text=True, timeout=35)
    if result.returncode:
        raise RuntimeError(f"{site['slot']} exited {result.returncode}: {result.stderr[-300:]}")
    return json.loads(result.stdout)


def status(site):
    code = f"slot={site['slot']!r};\n" + JOB_STATUS
    return remote(site, "python3 -c " + shlex.quote(code))


def fetch(site, status_):
    slot = site["slot"]
    if status_["owner_exit"] == 0:
        return remote(site, f"cat round1-{slot}-complete.json")
    return remote(site, f"CUDA_VISIBLE_DEVICES='' {REMOTE_PYTHON} -B source/records.py snapshot {slot} 1")


def export(receipts, statuses):
    campaign = load(ROOT / "campaign.json")
    plan = load(ROOT / "round1.json")
    assert digest(ROOT / "round1.json") == campaign["rounds"]["1"]
    run_hash = digest(ROOT / "campaign.json")
    rows, gaps = {}, []
    for slot, report in receipts.items():
        assert report["round"] == 1 and report["slot"] == slot and report["campaign_sha256"] == run_hash
        assigned = {tuple(entry) for entry in plan[slot]}
        seen = set()
        for row in report["scored"] + report["missing"]:
            key = row["config"], row["question"], row["seed"]
            assert key in assigned and key not in seen
            seen.add(key)
            if "correct" in row:
                assert type(row["correct"]) is bool and row["slot"] == slot and key not in rows
                rows[key] = row
            else:
                gaps.append(dict(row, slot=slot))
        assert seen == assigned
        if statuses[slot]["owner_exit"] == 0:
            assert not report["missing"]
        archive = ROOT / "archive" / f"{slot}.json"
        assert digest(archive) == campaign["archive"][slot]
        old = load(archive)
        assert old["gpu"] == campaign["gpu"][slot] and old["protocol_sha256"] == campaign["protocol_sha256"]
        for mode, previous in old["configs"].items():
            for row in previous:
                key = mode, row["question"], row["seed"]
                assert mode in ("fp","leap") and row["seed"] in (1,2) and key not in rows
                rows[key] = dict(row, slot=slot, round=0, protocol_sha256=campaign["protocol_sha256"])
    questions = [f"aime26_{i:02d}" for i in range(1,31)]
    expected = {(mode,q,seed) for mode in MODES for q in questions for seed in range(1,4)}
    assert len(expected) == campaign["planned_total"]
    assert set(rows) | {(m["config"],m["question"],m["seed"]) for m in gaps} == expected
    controls = ("fp","leap")
    summary, paired = {}, {}
    for mode in MODES:
        values = {}
        for seed in (1,2,3):
            group = [r for k,r in rows.items() if k[0] == mode and k[2] == seed]
            values[str(seed)] = dict(planned=30,scored=len(group),correct=sum(r["correct"] for r in group),
                                    capped=sum(r["termination"] == "length" for r in group))
        summary[mode] = dict(by_seed=values,total={key:sum(v[key] for v in values.values())
                                      for key in ("planned","scored","correct","capped")})
        for control in controls:
            if mode == control:
                continue
            changes = []
            for q in questions:
                for seed in (1,2,3):
                    a, b = rows.get((control,q,seed)), rows.get((mode,q,seed))
                    if a is None or b is None:
                        continue
                    assert (a["prompt_sha256"],a["cap"],a["slot"]) == (b["prompt_sha256"],b["cap"],b["slot"])
                    changes.append(dict(question=q,seed=seed,baseline_correct=a["correct"],candidate_correct=b["correct"]))
            paired[f"{mode}_vs_{control}"] = dict(count=len(changes),
                rescued=sum(not x["baseline_correct"] and x["candidate_correct"] for x in changes),
                regressed=sum(x["baseline_correct"] and not x["candidate_correct"] for x in changes),
                pairs=changes)
    columns = ("config","question","seed","slot","round","origin","correct","tokens","cap","termination",
               "prompt_sha256","output_sha256","protocol_sha256","result_sha256","score_sha256")
    temporary = ROOT / "cases.csv.pending"
    with temporary.open("w",newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        output.writeheader()
        output.writerows(rows[key] for key in sorted(rows))
    temporary.replace(ROOT/"cases.csv")
    write(ROOT/"site-closures.json",receipts)
    write(ROOT/"summary.json",dict(planned=len(expected),scored=len(rows),missing=gaps,by_config=summary,
        paired=paired,site_owners={slot:state["owner_exit"] for slot,state in statuses.items()}))
    print(f"{len(rows)}/{len(expected)} validated scores exported.",flush=True)


def main():
    args = ArgumentParser()
    args.add_argument("--watch",action="store_true")
    watch = args.parse_args().watch
    sites = load(ROOT/"routes.json")["sites"]
    assert {s["slot"] for s in sites} == {"a","b","c"}
    while True:
        by_slot, errors = {}, {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {s["slot"]:pool.submit(status,s) for s in sites}
            for slot, job in jobs.items():
                try:
                    by_slot[slot] = job.result()
                except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
                    errors[slot] = str(error)
        write(ROOT/"status.json",dict(utc=datetime.now(timezone.utc).isoformat(),sites=by_slot,errors=errors))
        if not errors and all(s["owner_exit"] is not None for s in by_slot.values()):
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = {s["slot"]:pool.submit(fetch,s,by_slot[s["slot"]]) for s in sites}
                receipts = {slot:job.result() for slot,job in jobs.items()}
            export(receipts,by_slot)
            return
        if not watch:
            return
        time.sleep(50)


if __name__ == "__main__":
    main()
