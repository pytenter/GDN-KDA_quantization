"""Validate and pair the packed and sampled draft paths against full-history B."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from prototype_case import HERE, read, source_hashes
from paired import MATCH, batch64, references, run_one, save, success, verify_case


ARMS = ("full_b", "optimized_f", "sampled_f")
LENGTHS = (4096, 8192)


def verify_proof(parent, refs):
    hashes = {}
    for n in LENGTHS:
        for batch in (2, 64):
            path = parent / f"check-{n}-b{batch}"
            success(path)
            proof = read(path / "sampled_stage0.json")
            assert (proof["length"], proof["batch"], proof["mode"]) == (n, batch, "check")
            assert proof["source_sha256"] == source_hashes()
            assert proof["decode_counts"]["exact_shadow_rows"] == batch * 64
            shadow = proof["fixed_input_shadow"]
            assert len(shadow) == 6 and all(x["kv_bytes_exact"] and x["logits_exact"] and x["greedy_exact"] for x in shadow)
            manifest = read(path / "manifest.json")
            ref = refs[n][0]
            if batch == 64:
                assert all(manifest[name] == ref[name] for name in MATCH)
            else:
                assert list(manifest["inputs"].items()) == list(ref["inputs"].items())[:2]
            for name in ("sampled_stage0.json", "timing.json", "manifest.json", "exit.json"):
                hashes[str(path / name)] = batch64.sha(path / name)
    return hashes


def verify(row, root, reference):
    if row["arm"] != "sampled_f":
        return verify_case(row, root, reference)
    out = root / row["receipt"]
    proof = read(out / "sampled_stage0.json")
    assert proof["mode"] == "formal" and proof["source_sha256"] == source_hashes()
    assert proof["batch"] == 64 and proof["length"] == row["context"]
    counts = proof["decode_counts"]
    assert counts["read_query_rows"] == 64 * 64 and counts["packed_write_slots"] == 4 * 64 * 64
    assert counts["exact_shadow_rows"] == 0
    files = verify_case(dict(row, arm="optimized_f"), root, reference)
    files["sampled_stage0.json"] = batch64.sha(out / "sampled_stage0.json")
    return files


def sampled_case(root, n, repeat, base, ref):
    path = root / "cases" / f"kda-{n}-b64-sampled_f-r{repeat}" / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    cmd = [sys.executable, "-B", "-u", str(HERE / "prototype_case.py"), "--mode", "formal",
           "--batch", "64", "--length", str(n), "--repeat", str(repeat), "--base", str(base), "--out", str(path)]
    print("START", n, "sampled_f", repeat, flush=True)
    with log.open("x") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    path.mkdir(exist_ok=True)
    save(path / "exit.json", dict(returncode=rc, argv=cmd))
    row = dict(context=n, arm="sampled_f", repeat=repeat, status="accepted", returncode=rc,
               receipt=str(path.relative_to(root)), log=str(log.relative_to(root)))
    try:
        row["files"] = verify(row, root, ref)
    except (AssertionError, OSError, KeyError, ValueError) as exc:
        row.update(status="failed", detail=repr(exc), tail=log.read_text(errors="replace").splitlines()[-12:])
    print(row["status"].upper(), n, "sampled_f", repeat, row.get("detail", ""), flush=True)
    return row


def identifier(row):
    return row["context"], row["arm"], row["repeat"]


def summarize(out, results):
    rows = {}
    for key, entry in sorted(results.items()):
        if entry["status"] != "accepted":
            continue
        path = out / entry["receipt"]
        assert all(batch64.sha(path / name) == expected for name, expected in entry["files"].items())
        raw = read(path / "timing.json")
        rows[key] = dict(context=key[0], arm=key[1], repeat=key[2], committed=raw["committed"], seconds=raw["seconds"],
                         tok_s=raw["committed"]/raw["seconds"], ms_per_round=raw["seconds"]*1000/64,
                         commits_per_req_per_round=raw["committed"]/(64*64), receipt=entry["receipt"])
    pairs = []
    for n in LENGTHS:
        for repeat in (1, 2, 3):
            a = n, "sampled_f", repeat
            for arm in ("full_b", "optimized_f"):
                b = n, arm, repeat
                if a not in rows or b not in rows:
                    continue
                x, y = rows[a], rows[b]
                output, reference = (read(out / record["receipt"] / "timing.json")["outputs"] for record in (x,y))
                pairs.append(dict(context=n, repeat=repeat, baseline=arm, ratio=x["tok_s"]/y["tok_s"],
                                  delta_ms=x["ms_per_round"]-y["ms_per_round"],
                                  delta_commit=x["commits_per_req_per_round"]-y["commits_per_req_per_round"],
                                  matching_recorded_segments=sum(value == reference[key] for key,value in output.items())))
    if rows:
        with (out / "timing.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
    (out / "paired.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    result = dict(accepted=len(rows), planned=18, arms=[], comparisons=[])
    for n in LENGTHS:
        for arm in ARMS:
            values = [r for (length, mode, _), r in rows.items() if (length, mode) == (n, arm)]
            if values:
                result["arms"].append(dict(context=n, arm=arm, n=len(values), **{
                    name: median(r[name] for r in values) for name in ("tok_s", "ms_per_round", "commits_per_req_per_round")}))
        for arm in ("full_b", "optimized_f"):
            values = [p for p in pairs if p["context"] == n and p["baseline"] == arm]
            if values:
                ratios = [r["ratio"] for r in values]
                result["comparisons"].append(dict(context=n, baseline=arm, n=len(values), median=median(ratios),
                                                 ratios=ratios, delta_ms=median(r["delta_ms"] for r in values)))
    save(out / "summary.json", result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--proof", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--base", type=Path, default=batch64.BASE)
    cli.add_argument("--report", action="store_true")
    cli.add_argument("--retry-failed", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / "index.jsonl"
    rows = {} if not journal.exists() else {identifier(r):r for r in map(json.loads,journal.read_text().splitlines())}
    if args.report:
        summarize(args.out, rows)
        return
    if args.proof is None or args.prior is None:
        cli.error("--proof and --prior are required for the live experiment")
    refs = references(args.prior)
    save(args.out / "manifest.json", dict(source_sha256=source_hashes(), qualification=verify_proof(args.proof, refs),
         reference={n:dict(hash=refs[n][1], inputs=refs[n][0]["inputs"]) for n in LENGTHS}, arms=ARMS, batch=64, rounds=64))
    for repeat in (1, 2, 3):
        for i,n in enumerate(LENGTHS):
            shift = (repeat-1+i) % 3
            for arm in ARMS[shift:] + ARMS[:shift]:
                k, ref = (n, arm, repeat), refs[n][0]
                existing = rows.get(k)
                if existing and existing["status"] == "accepted":
                    assert verify(existing, args.out, ref) == existing["files"]
                    print("RESUME", *k, flush=True)
                    continue
                if existing and not args.retry_failed:
                    raise RuntimeError(existing["log"])
                row = sampled_case(args.out,n,repeat,args.base,ref) if arm == "sampled_f" else run_one(args.out,n,arm,repeat,args.base,ref)
                batch64.append_receipt(journal, row)
                rows[k] = row
                summarize(args.out, rows)
                if row["status"] != "accepted":
                    raise RuntimeError(row["log"])
    assert len(rows) == 18 and all(r["status"] == "accepted" for r in rows.values())


if __name__ == "__main__":
    main()
