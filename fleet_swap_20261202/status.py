"""Read current device assignments and request progress without decoding any answer."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare import B,K0,LEG,LG0,LG1,R,RG,read
from gdn_return import Z,L


def locked(p):
    if not p.is_file():return False
    with p.open("rb") as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def snapshot(host):
    local=host=="ling"
    ext=B/"cohorts/kda_176k_canonical60"
    new=B/"cohorts/kda_176k_canonical60_fleet_20261202"
    roots=([(B/"run/gdn_sglang","GDN"),(LEG/"run/kda","KDA"),(ext/"run/kda","KDA"),(new/"run/kda","KDA")]
           if local else [(p/"run/kda","KDA") for p in [Z/"slot0",Z/"slot1",Z/"canonical60/slot0",Z/"canonical60/slot1"]]+
                         [(R/"slot0/run/gdn_sglang","GDN"),(R/"slot1/run/gdn_sglang","GDN")])
    cards=[("ling0","GPU-"+LG0),("ling1","GPU-"+LG1)] if local else [(f"slot{i}","GPU-"+u) for i,u in enumerate(RG)]
    root=L if local else R
    job_roots=(B,) if local else (R,Z)
    storage=(L/"storage/ack/verified.json") if local else (R/"storage-complete.json")
    if host=="host55":
        from host55 import DEVICES, ROOT55
        roots=[(ROOT55/"canonical60/run/kda","KDA")]
        cards=list(DEVICES.items())
        root=ROOT55/"ops"
        job_roots=(ROOT55,)
        storage=root/"checkpoint-verified.json"
    stats=subprocess.check_output(["nvidia-smi","--id="+",".join(uuid for _,uuid in cards),"--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    hw={parts[0]:dict(zip(("total_mib","used_mib","free_mib","util_percent"),map(int,parts[1:]))) for parts in
        (line.split(", ") for line in stats.strip().splitlines())}
    jobs={u:[] for _,u in cards}
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            proc=p.parent
            if proc.stat().st_uid!=os.getuid():continue
            cwd=(proc/"cwd").resolve()
            if not any(cwd==d or d in cwd.parents for d in job_roots):continue
            av=[s.decode(errors="replace") for s in p.read_bytes().split(b"\x00") if s]
            if not any(Path(a).name in ("worker.py","gdn_sglang_graph.py","graph_run.py","host55_graph_start.py","kda_worker.py","kda_fused_run.py",
                         "generate.py","gdn_sglang.py","gdn_kernel_check.py","kda_kernel_check.py") for a in av):continue
            env=(proc/"environ").read_bytes().split(b"\x00")
            cv=next((v.partition(b"=")[2].decode() for v in env if v.startswith(b"CUDA_VISIBLE_DEVICES=")),None)
            if cv not in jobs:continue
            stat=(proc/"stat").read_text().rsplit(")",1)[1].split()
            jobs[cv].append(dict(pid=int(proc.name),ppid=int(stat[1]),ticks=stat[19],entry=next(Path(v).name for v in av if v.endswith(".py")),args=av[av.index(next(v for v in av if v.endswith(".py")))+1:]))
        except (FileNotFoundError,ProcessLookupError,PermissionError,StopIteration):pass
    active={u:[] for _,u in cards}
    seen=set()
    for base,model in roots:
        for p in (base/"endpoints/formal").glob("*/*/*/start.json"):
            if (p.parent/"validated.json").is_file() or not locked(p.parent/"worker.lock"):continue
            if p.parent.resolve() in seen:continue
            seen.add(p.parent.resolve())
            s=read(p); gpu=s["runtime"]["gpu"]
            if gpu not in active:continue
            progress=p.parent/"progress.json"
            row=read(progress) if progress.is_file() else {}
            active[gpu].append(dict(model=model,question=s["question"],seed=s["seed"],method=s["method"],tokens=row.get("tokens",0),
                                     elapsed=row.get("elapsed"),start=s["start_utc"]))
    rows={}
    for role,uuid in cards:
        status=root/"devices"/role/"current.json"
        current=read(status) if status.exists() else {}
        rows[role]=dict(uuid=uuid,hardware=hw[uuid],workers=jobs[uuid],active=active[uuid],
                        placement_phase=current.get("phase"),new_admission=(root/"devices"/role/"admission.json").is_file())
    return dict(host=host,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),devices=rows,storage_receipt=storage.is_file())


if __name__=="__main__":
    assert sys.argv[1] in ("ling","rental","host55")
    print(json.dumps(snapshot(sys.argv[1]),sort_keys=True))

