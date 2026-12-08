"""Recompute tables from closed, full-batch PRO 6000 timing receipts."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

cli = ArgumentParser()
cli.add_argument("root", type=Path)
root = cli.parse_args().root
out = root / "results"
raw = out / "attempts.jsonl"
keys = {}
for line in raw.read_text().splitlines() if raw.exists() else []:
    row = json.loads(line)
    cfg = row["config"]
    key = tuple(cfg[k] for k in ("model","context","precision","strategy","budget")) + (row["batch"],row["repeat"])
    if key not in keys or row["status"] == "ok" or keys[key]["status"] != "ok":
        keys[key] = row
points = defaultdict(dict)
for key, row in keys.items():
    points[key[:-1]][key[-1]] = row

def timings(rows):
    return {rep: row for rep,row in rows.items() if row["status"] == "ok"}

def throughput(rows):
    valid = timings(rows)
    if valid:
        text = f"{median(row['tok_s'] for row in valid.values()):.3f}"
        return text if len(valid) == 3 else f"{text} ({len(valid)}/3)"
    if rows:
        last = max(rows.values(), key=lambda row:row["end_unix"])
        return f"{last['status']} · {last['stage']}"
    return "未运行"

def table(stream, headers, rows):
    stream.write("| " + " | ".join(headers) + " |\n")
    stream.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
    for row in rows:
        stream.write("| " + " | ".join(map(str,row)) + " |\n")
    stream.write("\n")

with (out/"timing.csv").open("w") as stream:
    headers="model context precision strategy budget batch repeat status stage steps total elapsed tok_s graph_steps peak_reserved_bytes peak_allocated_bytes accepted proposed refresh_count path".split()
    writer=csv.DictWriter(stream,fieldnames=headers,extrasaction="ignore")
    writer.writeheader()
    for _,row in sorted(keys.items()):
        writer.writerow(dict(row,**row["config"]))

pairs=[]
def paired(a,b,label):
    left,right=timings(points[a]),timings(points[b])
    items=[]
    for r in sorted(left.keys() & right.keys()):
        l,ref=left[r],right[r]
        assert l["steps"] == ref["steps"] and l["batch"] == ref["batch"]
        v=l["tok_s"]/ref["tok_s"]
        pairs.append(dict(model=a[0],context=a[1],batch=a[5],candidate=l["config"],control=ref["config"],
                          comparison=label,repeat=r,speed_ratio=v,candidate_path=l["path"],control_path=ref["path"]))
        items.append(v)
    return f"{median(items):.3f}×" if len(items)==3 else "—"

def setting(path, field):
    return json.loads(path.read_bytes())[field] if path.is_file() else None

budget=setting(root/"inputs/dual4090-final-budget.json","common_budget")
common=setting(out/"window-common.json","batch")
formal=[key for key,row in keys.items() if row["status"]=="ok"]
coverage=dict(configurations_with_timing=len({key[:5] for key in formal}),target_configurations=40,
              points_with_any_valid_repeat=len({key[:-1] for key in formal}),valid_repeats=len(formal),
              points_with_three_valid_repeats=sum(len(timings(p))==3 for p in points.values()),
              selected_budget=budget,window_common_batch=common)
(out/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")

with (out/"report.md").open("w") as stream:
    stream.write("# RTX PRO 6000 Blackwell Server Edition 96 GB\n\n"
                 "600 W，单卡 TP1，SGLang。4K 为 64 个 CUDA Graph 普通解码步。32K 为 256 个引擎解码轮。"
                 "忽略 EOS 以维持满批。加载、预填充、预热和捕图均在计时外。\n\n")
    stream.write(f"已有有效计时的逻辑配置 {coverage['configurations_with_timing']}/40。"
                 f"有效测速点 {coverage['points_with_any_valid_repeat']}，其中 "
                 f"{coverage['points_with_three_valid_repeats']} 个有三次有效重复。有效重复 "
                 f"{coverage['valid_repeats']} 次。主预算 K* 为 {budget if budget is not None else '待双 4090 正式汇总'}。\n\n")
    stream.write("## KDA 4K\n\n")
    rows=[]
    for batch in (32,128,256):
        fp,lq=[("kda","4096",p,"A",0,batch) for p in ("fp","lq")]
        rows.append((batch,throughput(points[fp]),throughput(points[lq]),paired(lq,fp,"LQ-A / FP-A")))
    table(stream,("真实 batch","FP32 tok/s","LeapQuant W16 tok/s","同轮 LQ/FP"),rows)

    stream.write("## 32K 主表\n\n")
    rows=[]
    pair_rows=[]
    sizes=(4,8,16,32,64,128,256)
    for model in ("gdn","kda"):
        for precision in ("fp","lq"):
            for policy in "ABCDF":
                if policy in "CDF" and budget is None:
                    rows.append((model.upper(),precision,policy,*(["K* 待定"]*7),"—"))
                    continue
                k=budget if policy in "CDF" else 0
                results=[]
                for batch in sizes:
                    candidate=(model,"32K",precision,policy,k,batch)
                    results.append(points[candidate])
                    controls=[]
                    if precision=="lq":
                        controls.append(("LQ/FP","fp",policy,k))
                    if policy!="A":
                        controls.append((f"{policy}/A",precision,"A",0))
                    if policy in "CDF":
                        controls.append((f"{policy}/B",precision,"B",0))
                    for label,p,s,n in controls:
                        value=paired(candidate,(model,"32K",p,s,n,batch),label)
                        if value!="—":
                            pair_rows.append((model.upper(),precision,policy,batch,label,value))
                highest=max((b for b,group in zip(sizes,results) if len(timings(group))==3),default="—")
                rows.append((model.upper(),precision,policy,*(throughput(r) for r in results),highest))
    table(stream,("模型","精度","解码",*[str(x) for x in sizes],"最高三次全通过"),rows)
    if pair_rows:
        table(stream,("模型","精度","候选","batch","同轮配对","吞吐倍数"),pair_rows)

    stream.write("## 32K 窗口消融\n\n")
    rows=[]
    for model in ("gdn","kda"):
        for k in (1024,2048,4096,8192):
            if common is None:
                rows.append((model.upper(),k,"待核验","—","—","—","—"))
                continue
            c,d,f=[(model,"32K","lq",s,k,common) for s in "CDF"]
            rows.append((model.upper(),k,common,*(throughput(points[t]) for t in (c,d,f)),paired(f,d,"F/D")))
            for strategy in "CDF":
                if k!=4096:
                    paired((model,"32K","lq",strategy,k,common),(model,"32K","lq",strategy,4096,common),
                           f"{strategy} {k}/4096")
    table(stream,("模型","草稿历史预算","共同 batch","最近窗口 tok/s","草稿引导 tok/s","目标引导 tok/s","同轮 F/D"),rows)
    stream.write("逐次计时见 timing.csv。同轮比值见 paired.jsonl。完整收据在 attempts/。\n")
with (out/"paired.jsonl").open("w") as stream:
    for row in pairs:
        stream.write(json.dumps(row,allow_nan=False)+"\n")
