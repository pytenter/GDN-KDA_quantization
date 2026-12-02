"""One read-only paired progress check of the original jobs and both rental question shards."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from shards import CONTROL, EXPERIMENT, PROTOCOL, UUIDS, get_assignment, read, sha, slot_name, transfer, utc, write
from results import question_keys

sys.path.insert(0,str(EXPERIMENT/"run/health_monitor_3h_20261129T1203Z"))
from check_once import classify, snapshot
from monitor import gpu_processes, locked


def graph_workers(panel, cwd, status, script, devices):
    if (status/"manager.lock").exists():
        panel["supervisor"] = panel["supervisor"] or locked(status/"manager.lock")
    if not (status/"worker.json").is_file():
        return
    claim = read(status/"worker.json")
    matches = [p for p in devices if p["pid"] == claim["pid"] and str(p["ticks"]) == str(claim["ticks"]) and
               p["gpu"] == p["cvd"] == panel["device"] and p["cwd"] == str(cwd) and
               any(a == str(script) and b == claim["action"] for a,b in zip(p["argv"],p["argv"][1:]))]
    if matches:
        panel["workers"].extend(matches)
        panel["graph_phase"] = claim["action"]
        panel["graph_log"] = claim["log"]
        panel["graph_log_bytes"] = Path(claim["log"]).stat().st_size


def sample(plan, assignment_sha, temp):
    local = snapshot()
    data = local["KDA"]
    members = {f"{q}/{s}/{m}" for q,s,m in question_keys(plan,"origin")}
    central = data["completed"]
    data["completed"] = [key for key in central if key in members]
    data["expected"] = len(members)
    fence = CONTROL/"handoff/draining.json"
    if fence.is_file():
        key = read(fence)["reserved_next"].split("endpoints/formal/",1)[-1]
        data["active"] = [a for a in data["active"] if a["start"] or a["unit"] != key]
    devices = gpu_processes()
    cohort = EXPERIMENT/"cohorts/kda_176k"
    graph_workers(data,cohort,cohort/"run/kda_cuda_graph/handover",CONTROL/"kda_cuda_graph/graph_run.py",devices)
    gdn = local["GDN"]
    gdn_status = EXPERIMENT/"run/gdn_cuda_graph/handover"
    if (gdn_status/"draining.json").is_file():
        reserved = read(gdn_status/"draining.json")["next"]
        gdn["active"] = [a for a in gdn["active"] if a["start"] or a["unit"] != reserved]
    graph_workers(gdn,EXPERIMENT,gdn_status,EXPERIMENT/"gdn_cuda_graph/gdn_sglang_graph.py",devices)
    data["supervisor"] = data["supervisor"] or subprocess.call(["tmux","has-session","-t","kda-176k-fleet-coordinate"],
               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0
    live = {}
    if (CONTROL/"complete.json").is_file():
        location = CONTROL/"incoming/live"
    else:
        location = temp
        try:
            transfer("kda-rental.example.invalid:live/",str(location)+"/")
        except subprocess.CalledProcessError as error:
            return dict(local=local,central=central,rental={},transfer_error=error.returncode)
    for slot in (0,1):
        name=slot_name(slot)
        file=location/(name+".json")
        if file.is_file():
            row=read(file)
            expected={f"{q}/{s}/{m}" for q,s,m in question_keys(plan,name)}
            keys={a["unit"] for a in row["active"]}
            assert row["assignment"]==assignment_sha and row["protocol_sha256"]==PROTOCOL
            assert row["device"]==UUIDS[slot] and row["expected"]==len(expected)
            assert len(row["completed"])==len(set(row["completed"])) and not keys.intersection(row["completed"])
            assert (set(row["completed"])|keys)<=expected
            row["age_seconds"]=round(time.time()-row["unix"],1)
            live[name]=row
    return dict(local=local,central=central,rental=live)


def rental_status(a,b):
    if not a or not b:
        return "missing_remote_observation"
    if b["exit"]:
        return "panel_closed" if b["exit"]["returncode"]==0 and len(b["completed"])==b["expected"] else "worker_exit_failure"
    if b["age_seconds"]>150 or b["age_seconds"] < -60:
        return "stale_remote_observation"
    if not set(a["completed"]) <= set(b["completed"]):
        return "completion_disappeared"
    if not b["worker"] or b["worker"]["gpu"]!=b["device"] or len(b["active"])>1:
        return "needs_followup"
    if len(b["completed"])>len(a["completed"]):
        return "unit_completed"
    if a["active"] and b["active"]:
        before,after=a["active"][0],b["active"][0]
        if (before["unit"],before["start"])!=(after["unit"],after["start"]):
            return "next_request_started"
        if after["tokens"]>before["tokens"]:
            return "tokens_advancing"
    return "needs_followup"


def main():
    planfile=CONTROL/"assignment.json"
    plan,stamp=get_assignment(planfile),sha(planfile)
    with tempfile.TemporaryDirectory(dir=CONTROL) as work:
        temp=Path(work)
        a=sample(plan,stamp,temp)
        # The generator commits progress every 256 tokens. The exporter samples it every 18 s.
        time.sleep(55)
        b=sample(plan,stamp,temp)
        if any(rental_status(a["rental"].get(n),b["rental"].get(n))=="needs_followup"
               for n in ("slot0","slot1")):
            time.sleep(40)
            b=sample(plan,stamp,temp)
    states={f"{k} Ling":classify(x,b["local"][k]) for k,x in a["local"].items()}
    for panel in ("KDA","GDN"):
        first,last = a["local"][panel],b["local"][panel]
        key = panel+" Ling"
        if (states[key] == "needs_followup" and last.get("graph_phase") in ("qualify","smoke") and
            (first.get("graph_log") != last["graph_log"] or last["graph_log_bytes"] > first.get("graph_log_bytes",0))):
            states[key] = "graph_qualification_advancing"
    states.update({name:rental_status(a["rental"].get(name),b["rental"].get(name)) for name in ("slot0","slot1")})
    log=CONTROL/"health3h"
    log.mkdir(exist_ok=True)
    previous=log/"latest.json"
    new_failures={}
    old=read(previous)["after"] if previous.is_file() else None
    if old is None:
        prev=EXPERIMENT/"run/health_monitor_3h_20261129T1203Z/periodic/latest.json"
        if prev.exists():
            old={"local":read(prev)["panels"]}
    if old:
        if "central" in old and not set(old["central"])<=set(b["central"]):
            states["KDA central"]="completion_disappeared"
        for name,panel in b["local"].items():
            new_failures[name]=sorted(set(panel["failures"])-set(old["local"][name]["failures"]))
        if not set(old["local"]["GDN"]["completed"])<=set(b["local"]["GDN"]["completed"]):
            states["GDN Ling"]="completion_disappeared"
    receipt=dict(utc=utc(),assignment_sha256=stamp,before=a,after=b,states=states,new_failures=new_failures)
    file=log/(str(time.time_ns())+".json")
    write(file,receipt)
    write(previous,receipt)
    if (CONTROL/"complete.json").is_file():
        from hardware_summary import summarize
        summarize()
    print(json.dumps(dict(utc=receipt["utc"],states=states,new_failures=new_failures,central_validated=len(b["central"]),
                         receipt=str(file)),ensure_ascii=False))
    healthy={"unit_completed","tokens_advancing","next_request_started","panel_closed","graph_qualification_advancing"}
    return int(any(x not in healthy for x in states.values()) or any(new_failures.values()))


if __name__=="__main__":
    raise SystemExit(main())
