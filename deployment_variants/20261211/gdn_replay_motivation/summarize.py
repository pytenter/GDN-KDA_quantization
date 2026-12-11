"""Recompute the three tables directly from successful attempt receipts."""

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from runner import write


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def number(value):
    return "—" if value is None else f"{value:.3f}"


def markdown(path, title, headings, matrix, footnotes=()):
    lines = ["# "+title, "", "| " + " | ".join(headings) + " |",
             "| " + " | ".join("---" for _ in headings) + " |"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in matrix]
    lines += ["", *footnotes, ""]
    path.write_text("\n".join(lines))


def attempt(folder, expected, cap=None):
    complete = folder/"complete.json"
    if not complete.is_file():
        return None
    manifest = read(folder/"manifest.json")
    status = read(complete)
    groups = rows(folder/"batches.jsonl")
    requests = [r for group in groups for r in group["requests"]]
    assert len(requests) == len({r["id"] for r in requests}) == status["cases"] == expected
    for rec, item in zip(requests, manifest["inputs"]):
        assert rec["id"] == item["id"] and rec["input_sha256"] == item["input_sha256_uint32le"]
        assert rec["output_tokens"] == len(rec["output"])
        assert rec["output_sha256"] == sha256(array("I",rec["output"]).tobytes()).hexdigest()
    if cap is not None:
        assert all(x["output_tokens"]==cap for x in requests) and manifest["ignore_eos"]
    assert manifest["config"] == "A" or all(r["verify_rounds"] or
        (not manifest["ignore_eos"] and r["output_tokens"] == 1) for r in requests)
    assert len(manifest["inputs"]) == expected
    n_output = sum(r["output_tokens"] for r in requests)
    decode = sum(group["decode_tokens"] for group in groups)
    wall = sum(group["wall_seconds"] for group in groups)
    decode_wall = sum(group["decode_seconds"] for group in groups)
    verify_rounds = sum(r["verify_rounds"] for r in requests)
    commit = (n_output-len(requests))/verify_rounds if verify_rounds else None
    if decode:
        assert decode_wall > 0
    return dict(manifest=manifest, hist=status["physical"]["measured_batch_histogram"],
                graph_rounds=sum(v for k,v in status["physical"]["measured_batch_histogram"].items()
                                 if k.startswith("DECODE/") and k.endswith("/1")),
                e2e=n_output/wall, decode=decode/decode_wall if decode else None,
                total_tokens=n_output, decode_tokens=decode, wall=wall, decode_wall=decode_wall,
                verify_rounds=verify_rounds, commit=commit,
                gpu_mib=status.get("peak_timed_mib") or status["peak_used_mib"],
                startup_and_timing_peak_mib=status["peak_used_mib"],
                actual_batches=[x["actual_batch"] for x in groups], requests=requests)


def paired_gsm(root, output, batches):
    record = []
    timings = []
    token_pairs = []
    for batch in batches:
        attempts = {}
        for arm in ("A","B-Snapshot","B-Replay"):
            attempts[arm] = []
            for repeat in (1,2,3):
                actual = attempt(root/f"gsm-b{batch}-r{repeat}-{arm}",256,256)
                attempts[arm].append(actual)
                if actual:
                    timings.append(dict(config=arm, batch=batch, repeat=repeat,
                                        **{k:v for k,v in actual.items() if k not in ("manifest","requests")}))
        for config, all_rows in attempts.items():
            complete = [a for a in all_rows if a is not None]
            reference = attempts["B-Snapshot"]
            paired = []
            for current, base in zip(all_rows, reference):
                if current and base:
                    assert current["actual_batches"] == base["actual_batches"]
                    assert [r["input_sha256"] for r in current["requests"]] == [r["input_sha256"] for r in base["requests"]]
                    paired.append((current["e2e"]/base["e2e"],current["decode"]/base["decode"]))
            diagnostic = root/f"gsm-diagnostic-b{batch}-{config}"/"complete.json"
            stage = None
            if diagnostic.is_file():
                physical = read(diagnostic)["physical"]
                groups = rows(diagnostic.with_name("batches.jsonl"))
                if all("stage_diagnostic" in group for group in groups):
                    rounds = [x for g in groups for x in g["stage_diagnostic"]["verify_commits"]]
                    event_times = [x for g in groups for x in g["stage_diagnostic"]["events"]["verify"]]
                else:
                    rounds = physical["diagnostic_verify_commits"]
                    event_times = physical["diagnostic_stages_ms"]["verify"]
                if len(event_times)==len(rounds):
                    full = [s for s,accept in zip(event_times,rounds) if len(accept)==batch]
                    stage = mean(full) if full else None
            record.append(dict(batch=batch, config=config, repeats=len(complete),
                               e2e=median(x["e2e"] for x in complete) if complete else None,
                               decode=median(x["decode"] for x in complete) if complete else None,
                               commit=median(x["commit"] for x in complete) if complete and complete[0]["commit"] else None,
                               verify_ms_per_full_round=stage,
                               peak_mib=max(x["gpu_mib"] for x in complete) if complete else None,
                               e2e_speedup=median(x[0] for x in paired) if paired else None,
                               decode_speedup=median(x[1] for x in paired) if paired else None,
                               tail_batch=(complete[0]["actual_batches"][-1] if complete and batch not in
                                           (1, complete[0]["actual_batches"][-1]) else None)))
        for repeat,(snap,replay) in enumerate(zip(attempts["B-Snapshot"],attempts["B-Replay"]),1):
            if not (snap and replay):
                continue
            for left,right in zip(snap["requests"],replay["requests"]):
                assert left["id"] == right["id"]
                divergence = next((i for i,(a,b) in enumerate(zip(left["output"],right["output"]),1) if a!=b), None)
                token_pairs.append(dict(batch=batch, repeat=repeat, id=left["id"], first_divergence=divergence,
                                        snapshot_verify_rounds=left["verify_rounds"],
                                        replay_verify_rounds=right["verify_rounds"],
                                        snapshot_output_sha256=left["output_sha256"],
                                        replay_output_sha256=right["output_sha256"]))
    write(output/"gsm8k-rows.json", record)
    write(output/"gsm8k-repeats.json", timings)
    write(output/"gsm8k-token-pairs.json", token_pairs)
    headings = ["实际满批", "配置", "完成轮次", "含 prefill tok/s", "纯 decode tok/s", "每请求提交/轮",
                "验证与提交 ms/满轮", "峰值显存 MiB", "含 prefill / Snapshot", "纯 decode / Snapshot"]
    matrix = [[r["batch"], r["config"], f'{r["repeats"]}/3', *[number(r[k]) for k in (
        "e2e","decode","commit","verify_ms_per_full_round","peak_mib","e2e_speedup","decode_speedup")]]
        for r in record]
    tails = sorted({(r["batch"],r["tail_batch"]) for r in record if r["tail_batch"] is not None})
    note = "纯解码从最后一个请求收到首包计时，分子仅计此后生成的 token。该定义和含 prefill 指标分别配对。"
    if tails:
        note += " 各组按相同顺序包含尾批。" + " ".join(f"满批 {x} 的尾批为 {y}。" for x,y in tails)
    markdown(output/"table1-gsm8k.md","表 1 · GSM8K 整模型吞吐",headings,matrix,
             (note,"验证与提交数据来自独立 CUDA 事件诊断。计时覆盖目标验证、接受判定与状态提交。"))
    return record


def dram_trace(path, expected, names=None):
    if not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    header = next((i for i,line in enumerate(lines) if '"Metric Name"' in line and '"Metric Value"' in line),None)
    if header is None:
        return []
    metrics = defaultdict(dict)
    for item in DictReader(lines[header:]):
        key = item.get("Metric Name","")
        if key not in ("dram__bytes_read.sum","dram__bytes_write.sum"):
            continue
        kernel = item["Kernel Name"]
        if names and not any(name in kernel for name in names):
            continue
        unit = item["Metric Unit"].lower()
        scale = {"byte":1,"kbyte":1000,"mbyte":1000000,"gbyte":1000000000}.get(unit)
        if scale is None:
            return []
        metrics[item["ID"]][key] = float(item["Metric Value"].replace(",",""))*scale/(1<<20)
    both = ("dram__bytes_read.sum","dram__bytes_write.sum")
    if not metrics or any(set(v) != set(both) for v in metrics.values()):
        return []
    if len(metrics) % expected:
        return []
    launches = len(metrics)//expected
    vals = list(metrics.values())
    return [(sum(v[both[0]] for v in vals[i:i+launches]),sum(v[both[1]] for v in vals[i:i+launches]))
            for i in range(0,len(vals),launches)]


def layer(root, output):
    names = ["Snapshot","Replay 不合并","Replay 合并","Replay 完整轨迹摊销"]
    result = []
    source = root/"layer.json"
    if source.is_file():
        micro = read(source)
        snap = micro["Snapshot"]
        replay = micro["Replay"]
        count = snap["count"]
        merges = sum(r["merged"] for r in replay["rounds"])
        assert count == replay["count"] and 0 < merges < count
        state_mib = snap["full_state_bytes_per_slot"] * snap["batch"] / (1 << 20)
        latency = (median(snap["repeat_us_per_round"]),
                   mean(r["elapsed_us"] for r in replay["rounds"] if not r["merged"]),
                   mean(r["elapsed_us"] for r in replay["rounds"] if r["merged"]),
                   median(replay["repeat_us_per_round"]))
        writes = (5*snap["batch"],0,snap["batch"],snap["batch"]*merges/count)
        logical_write = (5*state_mib,0,state_mib,state_mib*merges/count)
        logical_read = (2*state_mib,state_mib,2*state_mib,state_mib*(1+merges/count))
        merges_by_row = (0,0,merges,merges)
        denominators = (count,count-merges,merges,count)
        snapshot_dram = dram_trace(root/"dram-Snapshot.csv",count,
                                   ("fused_sigmoid_gating_delta_rule","mamba_state_scatter"))
        replay_dram = dram_trace(root/"dram-Replay.csv",count,
                                 ("gdn_replayssm","advance_gdn_spec_cursors"))
        measured = (
            snapshot_dram,
            [x for x,r in zip(replay_dram,replay["rounds"]) if not r["merged"]],
            [x for x,r in zip(replay_dram,replay["rounds"]) if r["merged"]],
            replay_dram,
        )
        for i,name in enumerate(names):
            traffic = measured[i]
            result.append(dict(config=name, latency_us=latency[i], state_writes=writes[i],
                               full_state_read_mib=logical_read[i], full_state_write_mib=logical_write[i],
                               merged=merges_by_row[i], rounds=denominators[i],
                               dram_read_mib=mean(r for r,_ in traffic) if traffic else None,
                               dram_write_mib=mean(w for _,w in traffic) if traffic else None))
    else:
        result = [dict(config=x) for x in names]
    write(output/"layer-rows.json",result)
    matrix = [[r["config"], *[number(r.get(k)) for k in ("state_writes","full_state_read_mib","full_state_write_mib")],
               *[number(r[k]) if r.get(k) is not None else "未测" for k in ("dram_read_mib","dram_write_mib")],
               number(r.get("latency_us")),
               f'{r["merged"]}/{r["rounds"]} ({100*r["merged"]/r["rounds"]:.3f}%)'
               if "rounds" in r else "待测"] for r in result]
    profiling_error = any("ERR_NVGPUCTRPERM" in f.read_text(errors="replace")
                          for f in root.glob("dram-*.csv"))
    markdown(output/"table2-gdn-layer.md","表 2 · GDN 单层状态流量与延迟",
             ["配置","完整状态写出份/轮","逻辑完整状态读 MiB","逻辑完整状态写 MiB","DRAM 读 MiB",
              "DRAM 写 MiB","状态内核 µs/层/轮","含合并的轮数"],matrix,
             ("batch 32 由一条真实 GSM8K 第一层轨迹复制到 32 个独立状态槽。",
              "逻辑流量只计完整 FP32 状态，窗口记录及工作区另有流量。Snapshot 的 160 份含 128 份候选和 32 份提交。",
              "主结果使用完整轨迹的无探针 CUDA Graph 计时，分阶段来自单独的 CUDA 事件诊断。",
              "Nsight Compute 返回 ERR_NVGPUCTRPERM，设备性能计数器未开放。"
              if profiling_error else "DRAM 一栏以可核验的 Nsight Compute 实测为准。"))
    return result


def diagnostic(folder):
    if not (folder/"complete.json").is_file():
        return None
    batches = rows(folder/"batches.jsonl")
    c = read(folder/"complete.json")["physical"]
    # The overlapped scheduler may finish one already-enqueued verification
    # after each request. Match charged rounds against the engine's accepted
    # token counters before separating that uncharged drain.
    captured = []
    if all("stage_diagnostic" in g for g in batches):
        for group in batches:
            request, = group["requests"]
            record = group["stage_diagnostic"]
            captured.append(([request],record["events"],record["verify_commits"]))
    else:
        captured.append(([g["requests"][0] for g in batches],
                         c["diagnostic_stages_ms"],c["diagnostic_verify_commits"]))
    first = []
    all_draft = []
    all_verify = []
    drain = 0
    for requests,stages,rounds in captured:
        draft = [a+b for a,b in zip(stages["draft"],stages["_draft_extend_for_decode"])]
        verify = stages["verify"]
        assert len(draft)==len(verify)==len(rounds)
        extra = len(rounds)-sum(r["verify_rounds"] for r in requests)
        assert extra in (0,len(requests)), (extra,len(requests))
        skip = extra//len(requests)
        drain += extra
        idx = 0
        for req in requests:
            stop = idx+req["verify_rounds"]
            assert sum(x[0] for x in rounds[idx:stop]) == req["verify_rounds"]+req["accepted_drafts"]
            produced = 1
            for j in range(idx,stop):
                produced += rounds[j][0]
                if produced<=512:
                    first.append(draft[j])
            all_draft.extend(draft[idx:stop])
            all_verify.extend(verify[idx:stop])
            idx = stop+skip
        assert idx==len(rounds)
    return dict(draft_ms=mean(all_draft), verify_ms=mean(all_verify), draft_first512_ms=mean(first) if first else None,
                full_rounds=len(all_draft), first512_rounds=len(first), count=len(batches), drain_rounds=drain)


def speed(root, output):
    data = []
    per_pair = []
    for dataset in ("speed8","speed32"):
        raw = {}
        for arm in ("B-Replay","C-Replay"):
            pieces = [attempt(root/f"{dataset}-{arm}-block{i}",8) for i in (1,2)]
            good = [p for p in pieces if p]
            if not good:
                data.append(dict(dataset=dataset, config=arm, requests=0))
                continue
            requests = [r for g in good for r in g["requests"]]
            assert len({r["id"] for r in requests})==len(requests)
            raw[arm] = {}
            for block in (1,2):
                if pieces[block-1] is None:
                    continue
                for group in rows(root/f"{dataset}-{arm}-block{block}"/"batches.jsonl"):
                    r, = group["requests"]
                    r["decode_tok_s"] = group["decode_tokens"]/group["decode_seconds"] if group["decode_tokens"] else None
                    r["decode_seconds"] = group["decode_seconds"]
                    r["wall_seconds"] = group["wall_seconds"]
                    raw[arm][r["id"]] = r
            diagnostics = diagnostic(root/f"{dataset}-diagnostic-{arm}") or {}
            rounds = sum(r["verify_rounds"] for r in requests)
            data.append(dict(dataset=dataset, config=arm, requests=len(requests), batch=1,
                             input_min=min(r["prompt_tokens"] for r in requests),
                             input_max=max(r["prompt_tokens"] for r in requests),
                             output_mean=mean(r["output_tokens"] for r in requests),
                             stops=dict(Counter(r["finish"]["type"] for r in requests)),
                             commit=sum(r["output_tokens"]-1 for r in requests)/rounds if rounds else None,
                             decode_tps=sum(r["decode_tokens"] for r in good)/sum(r["decode_wall"] for r in good),
                             **diagnostics))
        b_rows = raw.get("B-Replay",{})
        c_rows = raw.get("C-Replay",{})
        for ident in sorted(b_rows.keys() & c_rows.keys()):
            a,b = b_rows[ident],c_rows[ident]
            assert a["id"]==b["id"] and a["input_sha256"]==b["input_sha256"]
            per_pair.append(dict(dataset=dataset, id=a["id"], same_output=a["output_sha256"]==b["output_sha256"],
                                 b_length=a["output_tokens"], c_length=b["output_tokens"],
                                 b_accept=(a["output_tokens"]-1)/a["verify_rounds"] if a["verify_rounds"] else None,
                                 c_accept=(b["output_tokens"]-1)/b["verify_rounds"] if b["verify_rounds"] else None,
                                 b_decode_tok_s=a["decode_tok_s"], c_decode_tok_s=b["decode_tok_s"],
                                 c_b_decode_ratio=b["decode_tok_s"]/a["decode_tok_s"]
                                 if a["decode_tok_s"] and b["decode_tok_s"] else None,
                                 c_b_wall_ratio=b["wall_seconds"]/a["wall_seconds"]))
    write(output/"speedbench-rows.json",data)
    write(output/"speedbench-pairs.json",per_pair)
    matrix = [[r["dataset"].replace("speed","")+"K",
               f'{r["input_min"]}–{r["input_max"]}' if r["requests"] else "—",
               r.get("batch","—"),r["config"],f'{r["requests"]}/16',
               *[number(r.get(k)) for k in ("draft_ms","draft_first512_ms","verify_ms","commit","output_mean","decode_tps")]]
              for r in data]
    markdown(output/"table3-speedbench.md","表 3 · SPEED-Bench 草稿历史开销",
             ["档位","实际输入 token","实际 batch","草稿策略","完成","草稿 ms/轮","首 512 草稿 ms/轮",
              "验证与提交 ms/轮","提交 token/轮","平均输出 token","纯解码 tok/s"],matrix,
             ("草稿时延含草稿提议和草稿续写阶段，独立诊断覆盖题单前四题。",
              "前 512 指前缀范围内结束的完整验证轮，预算 2,048 含 4 个开头位置。",
              "目标验证保留完整历史。自然 EOS 停止。"))
    return data


def main():
    parser = ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    batch_manifest = args.results/"common-batch.json"
    b = read(batch_manifest)["maximum"] if batch_manifest.is_file() else 1
    summary = dict(gsm=paired_gsm(args.results,args.output,sorted({1,b})),
                   layer=layer(args.results,args.output),speedbench=speed(args.results,args.output))
    write(args.output/"summary.json",summary)
    for name in ("gsm8k-rows","gsm8k-token-pairs","layer-rows","speedbench-rows","speedbench-pairs"):
        current = read(args.output/(name+".json"))
        if not current:
            continue
        keys = list(dict.fromkeys(k for r in current for k in r))
        with (args.output/(name+".csv")).open("w",newline="") as stream:
            writer = DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(current)


if __name__ == "__main__":
    main()
