"""Snapshot the 4K/8K experiment as a portable, CPU-recomputable directory."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import matrix
from measure import save


RECEIPTS = ("manifest.json", "timing.json", "exit.json", "capacity.json",
            "capacity_rejection.json", "target_mla_graph.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def copy_existing(source, target, names):
    files = [name for name in names if (source/name).is_file()]
    if files:
        target.mkdir(parents=True, exist_ok=True)
    for name in files:
        copyfile(source/name, target/name)
    return {name: digest(target/name) for name in files}


def compact_events(events):
    """Retain observed kernel paths, sizes and boundary counts."""
    identity = ("model", "phase", "execution", "path", "step", "flush", "candidate")
    counts = ("active_rows", "invocation_rows", "rows", "boundary_heads",
              "reset_boundary_heads")
    grouped = {}
    for event in events:
        key = tuple(event.get(field) for field in identity)
        if key not in grouped:
            grouped[key] = {**{field: value for field, value in zip(identity, key)
                               if value is not None}, "calls": 0}
        row = grouped[key]
        row["calls"] += 1
        for field in counts:
            if field in event:
                row[field] = row.get(field, 0) + event[field]
    return list(grouped.values())


def select_attempt(point, case, diagnostic):
    """Choose the same newest usable result as matrix.summarize."""
    fallback = None
    pending = None
    for attempt in sorted(point.glob("*/"), reverse=True):
        exit_path = attempt/"exit.json"
        if not exit_path.is_file():
            if pending is None:
                pending = attempt
            continue
        try:
            record = matrix.verified(attempt, case, diagnostic)
            if record and matrix.matching_adaptation(record[0]):
                return attempt, "ok", [], RECEIPTS
            if record:
                status = "source_mismatch"
                error = ["The receipt used different required adapter source hashes."]
            else:
                status, error = matrix.failure_details(exit_path)
            names = RECEIPTS
        except (AssertionError, ValueError, KeyError, TypeError, OSError) as exc:
            status, error = "invalid_receipt", [f"{type(exc).__name__}: {str(exc)[:300]}"]
            # Keep its closure and manifest, withhold timing that failed the
            # validator so the archive remains recomputable.
            names = ("manifest.json", "capacity.json", "exit.json")
        if fallback is None:
            fallback = attempt, status, error, names
    if fallback is not None:
        return fallback
    if pending is not None:
        return pending, "pending", [], ("manifest.json", "capacity.json")
    return None


def export_case(run, out, case, diagnostic):
    phase = "smoke" if diagnostic else "formal"
    selected = select_attempt(run/phase/matrix.case_name(case), case, diagnostic)
    if selected is None:
        return None
    attempt, status, errors, names = selected
    relative = attempt.relative_to(run)
    target = out/relative
    target.mkdir(parents=True, exist_ok=True)
    files = copy_existing(attempt, target, names)
    if status not in ("ok", "pending"):
        save(target/"failure-summary.json", dict(status=status, error=errors,
                                                 exit_sha256=files["exit.json"]))
    kernel = attempt/"kernel_calls.json"
    trace = attempt/"greedy_trace.json"
    if diagnostic and status == "ok" and kernel.is_file():
        ready = matrix.read(kernel)
        save(target/kernel.name, dict(factory_calls=ready["factory_calls"],
                                     path_events=compact_events(ready["path_events"]),
                                     source_sha256=digest(kernel),
                                     source_path=str(kernel.relative_to(run))))
    return dict(path=str(relative), phase=phase, status=status, files=files,
                greedy_trace_sha256=digest(trace) if diagnostic and trace.is_file() else None)


def export_qualifications(run, out):
    accepted_names = {
        f"{model}-{name}.json" for model in ("gdn", "kda")
        for name in ("rollback", "B-engine-replay", "F-engine-replay")
    }
    accepted_names.update(f"kda-{strategy}-engine-replay-mla.json" for strategy in "BF")
    accepted_names.add("kda-mla-graph.json")
    evidence = out/"qualification"
    evidence.mkdir()
    catalog = {}
    for path in sorted((run/"qualification").glob("*.json")):
        if path.name not in accepted_names:
            continue
        document = matrix.read(path)
        catalog[path.name] = dict(source=str(path.relative_to(run)), sha256=digest(path))
        if path.name.endswith("-rollback.json"):
            for trial in document.get("trials", []):
                trial["path_trace"] = compact_events(trial["path_trace"])
            save(evidence/path.name, document)
        else:
            copyfile(path, evidence/path.name)
    audit = run/"logs/rift-kernels.log"
    if audit.is_file():
        # The audit writes JSON at the end. GPU library initialization may
        # contribute a few stderr lines before it on the real server.
        lines = audit.read_text(errors="replace").splitlines()
        for i in reversed(range(len(lines))):
            if lines[i] != "{":
                continue
            try:
                record = json.loads("\n".join(lines[i:]))
            except ValueError:
                continue
            if isinstance(record, dict) and "cpu" in record and set(record) <= {"cpu", "cuda"}:
                payload = "rift-kernels.json"
                save(evidence/payload, record)
                catalog[payload] = dict(source=str(audit.relative_to(run)), sha256=digest(audit))
                break
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    out = args.out.absolute()
    if not run.is_dir():
        parser.error("Run root must be a directory")
    if out.resolve().is_relative_to(run):
        parser.error("Export destination must be outside the live run directory")
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    versions = copy_existing(source, out/"source", sorted(p.name for p in source.glob("*.py")))
    copy_existing(source, out/"source", ("launch.sh", "README.md", "ENGINE_REPLAY.md",
                                         "LING_ADAPTER.md", "RIFT.md", "F_AUDIT.md", "EXPORT.md"))
    copy_existing(run, out, ("frozen-inputs.json",))
    evidence = export_qualifications(run, out)
    catalog = []
    for diagnostic, batches in ((False, matrix.BATCHES), (True, (1, 2))):
        for case in matrix.cases(diagnostic, ("gdn", "kda"), matrix.MODES, (4096, 8192), batches):
            record = export_case(run, out, case, diagnostic)
            if record is not None:
                catalog.append(record)
    copy_existing(run/"blocked", out/"blocked",
                  sorted(p.name for p in (run/"blocked").glob("*.json")))
    matrix.summarize(out)
    summary = matrix.read(out/"summary.json")
    if any(digest(source/name) != checksum for name, checksum in versions.items()):
        raise RuntimeError("Reporting source changed while the snapshot was collected")
    save(out/"export.json", dict(
        schema="pro6000-vllm-lq-4k8k-evidence-v1",
        utc=datetime.now(timezone.utc).isoformat(),
        run=run.name, verified_formal=summary["completed"], planned=summary["expected"],
        formal_status_counts=dict(Counter(row["status"] for row in summary["rows"])),
        source_sha256=versions, qualifications=evidence, attempts=catalog,
        recompute=["python3", "-B", "source/matrix.py", ".", "--summary"],
    ))
    print(json.dumps(dict(export=str(out), verified_formal=summary["completed"],
                          planned=summary["expected"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
