"""Recompute the budget table and exact same-prompt pairs from formal receipts."""
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys

from verify import ORDER, POLICIES, load, qualification, rows

METRICS = ("decode_tok_s", "ttft_seconds", "end_to_end_seconds", "commit_per_round")


def dist(values):
    return {"n": len(values), "median": median(values), "range": [min(values), max(values)]} if values else {"n": 0}


def per_pair(all_rows, left, right):
    pairs = []
    common = sorted(all_rows[left].keys() & all_rows[right].keys())
    for qid in common:
        a, b = all_rows[left][qid], all_rows[right][qid]
        assert a["input_sha256_uint32le"] == b["input_sha256_uint32le"]
        x, y = a["output_ids"], b["output_ids"]
        equal = x == y
        first_difference = next((i for i,(v,w) in enumerate(zip(x,y), 1) if v != w), min(len(x),len(y))+1)
        pairs.append(dict(pair=f"{left}/{right}", id=qid, input_sha256=a["input_sha256_uint32le"],
                          output_equal=equal, first_difference=None if equal else first_difference,
                          output_tokens=[len(x),len(y)], finish=[a["finish"],b["finish"]],
                          ratios={k:a[k]/b[k] for k in METRICS if a[k] is not None and b[k]}))
    return pairs


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_json(path, data):
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temporary.replace(path)


def main(root):
    diagnostics, initial_matched = qualification(root)
    report = root / "report"
    report.mkdir(exist_ok=True)
    all_rows, timing, table, pairs, comparisons, failed = {}, [], [], [], [], []
    expected = set(load(root/"dataset.json")["initial"])
    for config in ORDER:
        a = rows(root, "first", config)
        b = rows(root, "second", config)
        assert not (a.keys() & b.keys())
        selected = {**a, **b}
        all_rows[config] = {qid: row for qid,(row,_) in selected.items()}
        for row,path in selected.values():
            metrics = {k:v for k,v in row.items() if k not in ("output_ids","refresh","finish","target_attention_layers")}
            timing.append(dict(**metrics, stop_reason=row["finish"]["type"],
                               first_selection=row["refresh"]["initial"], decode_refresh=row["refresh"]["decode"],
                               source=str(path.relative_to(root))))
        for path in sorted((root/"attempts").glob(f"*/{config}/*/*/failure.json")):
            failed.append({"config":config,"receipt":str(path.relative_to(root)),**load(path)})
        sample = [row for row,_ in selected.values()]
        refresh_times = [event["gpu_ms"] for events in diagnostics[config].values() for event in events[1:]]
        table.append(dict(config=config, budget=int(config[1:]), strategy=POLICIES[config[0]],
                          completed=len(sample), missing_ids=sorted(expected-selected.keys()),
                          **{k:dist([r[k] for r in sample if r[k] is not None]) for k in METRICS},
                          decode_refresh=dist([r["refresh"]["decode"] for r in sample]),
                          refresh_gpu_ms=dist(refresh_times)))
    matrix = [(f"{a}{n}",f"{b}{n}") for n in (1024,2048,4096,8192) for a,b in (("D","C"),("F","C"),("F","D"))]
    matrix.extend((f"F{b}",f"F{a}") for a,b in combinations((1024,2048,4096,8192),2))
    for a,b in matrix:
        records = per_pair(all_rows,a,b)
        pairs.extend(records)
        same = [r for r in records if r["output_equal"]]
        def aggregate(records):
            return {key:dist([r["ratios"][key] for r in records if key in r["ratios"]]) for key in METRICS}
        comparisons.append(dict(pair=f"{a}/{b}", paired=len(records), equal=len(same),
                                all=aggregate(records), identical=aggregate(same)))
    total = len(timing)
    summary = dict(planned=192, completed=total, missing=192-total,
                   failed_attempts=failed, initial_matched=initial_matched, table=table, comparisons=comparisons)
    if total == 192:
        summary["fastest"] = dict(decode=max(table,key=lambda row:row["decode_tok_s"]["median"])["config"],
                                  end_to_end=min(table,key=lambda row:row["end_to_end_seconds"]["median"])["config"],
                                  commits=max(table,key=lambda row:row["commit_per_round"]["median"])["config"])
    write_json(report/"summary.json", summary)
    if timing:
        write_csv(report/"timing.csv", timing)
    with (report/"paired.jsonl").open("w") as stream:
        for row in pairs:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    with (report/"summary.md").open("w") as stream:
        stream.write(f"# GDN 草稿 KV 预算测速\n\n正式收据 {total}/192。\n\n")
        stream.write("| 预算 | 策略 | n | tok/s | TTFT s | 整题 s | 提交/轮 | 刷新数 | 刷新 GPU ms |\n")
        stream.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in sorted(table, key=lambda x:(x["budget"], x["config"][0])):
            values = [f'{row[k]["median"]:.3f}' if row[k]["n"] else "—"
                      for k in (*METRICS,"decode_refresh","refresh_gpu_ms")]
            stream.write("| "+" | ".join(map(str,(row["budget"],row["strategy"],row["completed"],*values)))+" |\n")
        stream.write("\n| 配对 | n | 输出一致 | tok/s 比 | TTFT 比 | 整题比 |\n"
                     "|---|---:|---:|---:|---:|---:|\n")
        for row in comparisons:
            values = [f'{row["all"][k]["median"]:.3f}' if row["all"][k]["n"] else "—" for k in METRICS[:3]]
            stream.write("| "+" | ".join(map(str,(row["pair"],row["paired"],row["equal"],*values)))+" |\n")
    print(f"verified formal receipts: {total}/192")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
