"""Verify all three site snapshots and assemble the six-arm table."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import time
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[1]
MODES=("fp","r128","damp16","leap","native_full","native_f2048")
SEEDS=(1,2,3)
PYTHON="/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python"


def fetch(route):
    command=f"cd {shlex.quote(route['run'])} && CUDA_VISIBLE_DEVICES='' {PYTHON} -B source/ledger.py snapshot {route['slot']}"
    for attempt in range(3):
        try:
            process=subprocess.run(route["ssh"]+[command],capture_output=True,text=True,timeout=42,check=True)
            return json.loads(process.stdout)
        except (subprocess.SubprocessError,json.JSONDecodeError):
            if attempt==2:
                raise
            time.sleep(1+attempt)


def merge(sites, plan):
    all_rows={}
    status={}
    for snapshot in sites:
        site=snapshot["slot"]
        qset=set(plan["slots"][site]["questions"])
        history=snapshot["history"]
        rows=[*history["rows"],*history["gaps"],*snapshot["scored"],*snapshot["missing"]]
        goals={(mode,q,seed) for mode in MODES for q in qset for seed in SEEDS}
        seen=set()
        for row in rows:
            key=(row["config"],row["question"],row["seed"])
            assert key in goals and key not in seen and key not in all_rows,(site,key)
            seen.add(key)
            if "correct" in row:
                assert type(row["correct"]) is bool
            all_rows[key]=dict(row,slot=site,state="scored" if "correct" in row else row.get("state",row.get("status")))
        assert seen==goals and snapshot["gpu"]==plan["slots"][site]["gpu"]
        status[site]=dict(current=snapshot["current"],ordinary_scored=len(history["rows"]),
                         ordinary_missing=len(history["gaps"]),new_scored=len(snapshot["scored"]),
                         new_missing=len(snapshot["missing"]),stamp=snapshot["stamp"])
    assert len(all_rows)==plan["expected"]==540
    return all_rows,status


def write(sites):
    plan=json.loads((ROOT/"plan.json").read_bytes())
    rows,status=merge(sites,plan)
    stats={}
    for mode in MODES:
        by_seed={}
        for seed in SEEDS:
            chosen=[r for (m,q,s),r in rows.items() if m==mode and s==seed and "correct" in r]
            by_seed[str(seed)]=dict(scored=len(chosen),correct=sum(row["correct"] for row in chosen),
                                    length=sum(row["termination"]=="length" for row in chosen))
        stats[mode]=dict(seeds=by_seed,scored=sum(r["scored"] for r in by_seed.values()),
                         correct=sum(r["correct"] for r in by_seed.values()),
                         length=sum(r["length"] for r in by_seed.values()))
    paired=[]
    for candidate in MODES:
        for reference in ("fp","leap","native_full"):
            if candidate==reference or (reference=="native_full" and candidate!="native_f2048"):
                continue
            pairs=[]
            for question in sorted({q for _,q,_ in rows}):
                for seed in SEEDS:
                    lhs,rhs=rows[candidate,question,seed],rows[reference,question,seed]
                    if "correct" in lhs and "correct" in rhs:
                        pairs.append((lhs,rhs))
            paired.append(dict(candidate=candidate,reference=reference,n=len(pairs),
                               restored=sum(a["correct"] and not b["correct"] for a,b in pairs),
                               regressed=sum(b["correct"] and not a["correct"] for a,b in pairs)))
    report=ROOT/"report"
    report.mkdir(exist_ok=True)
    temporary=report/"cases.tmp"
    with temporary.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted({key for r in rows.values() for key in r}))
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    temporary.replace(report/"cases.csv")
    summary=dict(updated=datetime.now(timezone.utc).isoformat(),slots=status,scored=sum(v["scored"] for v in stats.values()),
                 expected=len(rows),new_speculative_scored=sum(stats[m]["scored"] for m in MODES[4:]), counts=stats,
                 gaps=dict(Counter(row["state"] for row in rows.values() if "correct" not in row)),paired=paired)
    temp=report/"summary.tmp"
    temp.write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    temp.replace(report/"summary.json")
    print(json.dumps(summary,ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    routes=json.loads((ROOT/"routes.json").read_bytes())["sites"]
    assert {r["slot"] for r in routes}=={"a","b","c"}
    by_slot={r["slot"]:r for r in routes}
    # A and C share an SSH gateway, where concurrent probes have disconnected.
    with ThreadPoolExecutor(max_workers=2) as workers:
        b=workers.submit(fetch,by_slot["b"])
        write([fetch(by_slot["a"]),b.result(),fetch(by_slot["c"])])
