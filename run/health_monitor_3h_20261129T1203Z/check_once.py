"""Take one paired observation of the formal queues and save a receipt for the next check."""
import json
import os
import subprocess
import time
from datetime import datetime, timezone

from monitor import OUT, PANELS, gpu_processes, panel, read


def snapshot():
    procs = gpu_processes()
    tmux = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"],
                          capture_output=True, text=True, timeout=10)
    if tmux.returncode and "no server running" not in tmux.stderr and "no sessions" not in tmux.stderr:
        raise RuntimeError(tmux.stderr.strip() or "could not query tmux")
    sessions = set(tmux.stdout.splitlines())
    return {name: panel(name, procs, sessions) for name in PANELS}


def classify(before, after):
    a, b = before["active"], after["active"]
    if after["invalid"] or after["protocol"] != before["protocol"]:
        return "protocol_or_receipt_mismatch"
    if not set(before["completed"]) <= set(after["completed"]):
        return "completion_disappeared"
    if len(b) > 1 or len(after["workers"]) > 1:
        return "multiple_workers_or_active_units"
    if any(w["gpu"] != after["device"] or w["cvd"] != after["device"] for w in after["workers"]):
        return "worker_gpu_mismatch"
    if any(v["protocol"] and v["protocol"] != after["protocol"] for v in b):
        return "request_protocol_mismatch"
    if len(after["completed"]) + len(after["failures"]) == after["expected"]:
        return "panel_closed"
    if len(after["completed"]) > len(before["completed"]):
        return "unit_completed"
    if len(a) == len(b) == 1 and after["workers"]:
        if (a[0]["unit"], a[0]["start"]) == (b[0]["unit"], b[0]["start"]):
            if b[0]["tokens"] > a[0]["tokens"]:
                return "tokens_advancing"
            if b[0]["tokens"] < a[0]["tokens"]:
                return "counter_went_back"
        elif b[0]["tokens"] > 0:
            return "next_request_started"
    return "needs_followup"


def main():
    history = OUT / "periodic"
    history.mkdir(exist_ok=True)
    prev_path = history / "latest.json"
    previous = read(prev_path)["panels"] if prev_path.exists() else read(OUT / "latest.json")["panels"]
    t0 = time.monotonic()
    first = snapshot()
    time.sleep(25)
    last = snapshot()
    now = datetime.now(timezone.utc)
    summary = {}
    for name, data in last.items():
        previous_panel = previous[name]
        status = classify(first[name], data)
        if data["protocol"] != previous_panel["protocol"] or not set(previous_panel["completed"]) <= set(data["completed"]):
            status = "protocol_or_history_changed"
        summary[name] = dict(status=status, completed=len(data["completed"]), expected=data["expected"],
                             new_completions=len(set(data["completed"]) - set(previous_panel["completed"])),
                             new_failures=sorted(set(data["failures"]) - set(previous_panel["failures"])),
                             failures_total=len(data["failures"]), supervisor=data["supervisor"],
                             first=[(a["unit"], a["tokens"]) for a in first[name]["active"]],
                             last=[(a["unit"], a["tokens"]) for a in data["active"]],
                             gpu_pids=[w["pid"] for w in data["workers"]])
    receipt = dict(utc=now.isoformat(), sample_interval_s=round(time.monotonic() - t0, 2),
                   panels=last, first_panels=first, summary=summary)
    path = history / (now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    tmp = history / ("latest." + str(os.getpid()) + ".tmp")
    os.link(path, tmp)
    os.replace(tmp, prev_path)
    print(json.dumps(dict(utc=receipt["utc"], seconds=receipt["sample_interval_s"],
                          receipt=str(path), panels=summary), ensure_ascii=False))
    good = {"tokens_advancing", "unit_completed", "next_request_started", "panel_closed"}
    return int(any(v["status"] not in good or v["new_failures"] for v in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
