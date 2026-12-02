"""Observe the two formal panels for three hours without opening their outputs for writing."""
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DURATION, INTERVAL, STALL = 10800, 60, 300
PANELS = {
    "GDN": (ROOT, "run/gdn_sglang", "gdn_sglang.py", "hm1129_gdn_overflow_exportfix",
            "GPU-ea000001-0000-4000-8000-000000000001"),
    "KDA": (ROOT / "cohorts/kda_176k", "run/kda", "kda_fused_run.py", "hm1128_kda_176k",
            "GPU-ea000002-0000-4000-8000-000000000002"),
}


def utc():
    return datetime.now(timezone.utc)


def save(name, data):
    dst = OUT / name
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(dst)


def append(name, data):
    with (OUT / name).open("a") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path):
    return json.loads(path.read_bytes())


def locked(path):
    try:
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def gpu_processes():
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                   "--format=csv,noheader,nounits"], timeout=12, text=True)
    result = []
    for row in rows.splitlines():
        gpu, pid = (c.strip() for c in row.split(",", 1))
        if not pid.isdigit():
            continue
        proc = Path("/proc") / pid
        try:
            cmd = (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
            workdir = str((proc / "cwd").resolve(strict=True))
            if not any(str(c[0]) == workdir for c in PANELS.values()):
                continue
            cvd = next((e.partition(b"=")[2].decode() for e in (proc / "environ").read_bytes().split(b"\0")
                        if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "")
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        result.append(dict(pid=int(pid), ppid=int(fields[1]), ticks=int(fields[19]),
                           gpu=gpu, cvd=cvd, cwd=workdir, argv=cmd))
    return result


def panel(name, gpu, sessions):
    cwd, sub, script, supervisor, device = PANELS[name]
    base = cwd / sub
    raw = (base / "endpoint_protocol.json").read_bytes()
    protocol = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    expected = {f"{q}/{s}/{m}" for q in protocol["cases"] for s in protocol["historical_seeds"]
                for m in protocol["formal_methods"]}
    formal = base / "endpoints/formal"
    done, bad, active = [], [], []
    for path in formal.glob("*/*/*/validated.json"):
        key = path.parent.relative_to(formal).as_posix()
        val = read(path)
        if (key in expected and f"{val['sample']}/{val['seed']}/{val['method']}" == key
                and val.get("protocol_sha256") == digest and val.get("token_count", -1) >= 0):
            done.append(key)
        else:
            bad.append(key)
    for path in formal.glob("*/*/*/worker.lock"):
        if not locked(path):
            continue
        unit = path.parent
        start, prog = unit / "start.json", unit / "progress.json"
        meta = read(start) if start.exists() else {}
        d = read(prog) if prog.exists() else {}
        active.append(dict(unit=unit.relative_to(formal).as_posix(), start=meta.get("start_utc"),
                           protocol=meta.get("protocol_sha256"), tokens=d.get("tokens", 0),
                           progress_mtime=prog.stat().st_mtime if prog.exists() else None))
    workers = [p for p in gpu if p["cwd"] == str(cwd) and any(
        Path(a).name == script and b == "formal" for a, b in zip(p["argv"], p["argv"][1:]))]
    fails = sorted(p.stem for p in (base / "continuation_20261129/failures").glob("*.json"))
    return dict(protocol=digest, expected=len(expected), completed=sorted(done), invalid=bad,
                failures=fails, active=active, workers=workers, supervisor=supervisor in sessions, device=device)


def run():
    lock = (OUT / "monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / "start.json").exists():
        raise RuntimeError("this observation window already has a start receipt")
    start = utc()
    t0 = time.monotonic()
    identity = dict(host=socket.gethostname(), boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    pid=os.getpid(), start=start.isoformat(), due=(start + timedelta(seconds=DURATION)).isoformat(),
                    duration_s=DURATION, interval_s=INTERVAL, stall_s=STALL)
    save("start.json", identity)
    (OUT / "alerts.jsonl").touch(exist_ok=True)
    baseline, latest, markers, last_move = {}, {}, {}, {}
    seen_failures, open_alerts = {}, {}
    count = incident_count = 0
    good = {n: 0 for n in PANELS}
    while True:
        elapsed = time.monotonic() - t0
        now = utc().isoformat()
        sample = dict(utc=now, elapsed_s=round(elapsed, 2), panels={}, errors={})
        observed_issues = {}
        try:
            devices = gpu_processes()
            sessions = set(subprocess.check_output(["tmux", "list-sessions", "-F", "#{session_name}"],
                                                   text=True, timeout=8).splitlines())
        except Exception as exc:
            devices = sessions = None
            sample["errors"]["telemetry"] = str(exc)
            observed_issues["telemetry"] = str(exc)
        for name in PANELS:
            if devices is None:
                continue
            try:
                row = panel(name, devices, sessions)
                sample["panels"][name] = row
                first = name not in baseline
                if first:
                    baseline[name] = row
                    seen_failures[name] = set(row["failures"])
                latest[name] = row
                good[name] += 1
                marker = (tuple(row["completed"]), tuple(row["failures"]), tuple(
                    (a["unit"], a["start"], a["tokens"]) for a in row["active"]))
                if markers.get(name) != marker:
                    last_move[name] = elapsed
                markers[name] = marker
                new = sorted(set(row["failures"]) - seen_failures[name])
                if new:
                    append("alerts.jsonl", dict(utc=now, event="new_failure", panel=name, units=new))
                    incident_count += len(new)
                    seen_failures[name].update(new)
                problems = []
                if row["invalid"] or row["protocol"] != baseline[name]["protocol"]:
                    problems.append("invalid completion metadata or changed protocol")
                if not set(baseline[name]["completed"]) <= set(row["completed"]):
                    problems.append("a baseline completion disappeared")
                if len(row["active"]) > 1 or len(row["workers"]) > 1:
                    problems.append("multiple active units or owned GPU workers")
                if any(w["gpu"] != row["device"] or w["cvd"] != row["device"] for w in row["workers"]):
                    problems.append("formal worker GPU identity differs from assigned GPU")
                if any(a["protocol"] and a["protocol"] != row["protocol"] for a in row["active"]):
                    problems.append("active unit protocol differs from panel")
                if len(row["completed"]) + len(row["failures"]) < row["expected"]:
                    if not row["supervisor"] and not row["workers"] and elapsed - last_move[name] >= 2 * INTERVAL:
                        problems.append("queue supervisor and formal worker absent")
                    elif elapsed - last_move[name] >= STALL:
                        problems.append("no token, unit, completion or failure change for five minutes")
                if problems:
                    observed_issues[name] = ", ".join(problems)
            except Exception as exc:
                sample["errors"][name] = str(exc)
                observed_issues[name] = "observation failed: " + str(exc)
        for issue, detail in observed_issues.items():
            if open_alerts.get(issue) != detail:
                append("alerts.jsonl", dict(utc=now, event="alert", panel=issue, detail=detail))
                incident_count += 1
        for issue in open_alerts.keys() - observed_issues.keys():
            if issue in sample["panels"] or (issue == "telemetry" and devices is not None):
                append("alerts.jsonl", dict(utc=now, event="recovered", panel=issue, previous=open_alerts[issue]))
            else:
                observed_issues[issue] = open_alerts[issue]
        open_alerts = observed_issues
        count += 1
        sample["number"] = count
        append("samples.jsonl", sample)
        save("latest.json", sample)
        if elapsed >= DURATION:
            break
        target = min(DURATION, (int((time.monotonic() - t0) // INTERVAL) + 1) * INTERVAL)
        time.sleep(max(0., target - (time.monotonic() - t0)))
    save("summary.json", dict(**identity, end=utc().isoformat(), elapsed_s=round(time.monotonic() - t0, 2),
                             samples=count, usable_samples=good, incidents=incident_count, open_alerts=open_alerts,
                             baseline=baseline, final=latest))


if __name__ == "__main__":
    run()
