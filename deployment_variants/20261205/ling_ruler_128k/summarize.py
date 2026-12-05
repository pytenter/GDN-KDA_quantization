"""Score verified C/D pairs with the pinned NVIDIA RULER metric."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import json
import re
import runpy


def read(path):
    return json.loads(path.read_text())


def clean(answer):
    return re.sub(r"[\x00-\x1f]", "\n", answer.strip()).strip()


def value_origins(tokenizer, tokens, answer, origins, values):
    if tokenizer is None:
        return {}
    prefix = [tokenizer.decode(tokens[:i], skip_special_tokens=True) for i in range(len(tokens)+1)]
    assert prefix[-1] == answer and all(answer.startswith(p) for p in prefix)
    lengths = list(map(len, prefix))
    out = {}
    for value in values:
        entries = []
        for match in re.finditer(re.escape(value), answer):
            start,end = match.span()
            positions = [i for i,(lo,hi) in enumerate(zip(lengths,lengths[1:]))
                         if lo<end and hi>start and hi>lo]
            entries.append(dict(tokens=positions, origins=[origins[i] for i in positions],
                                wholly_drafted=bool(positions) and all(origins[i]=="accepted_draft" for i in positions)))
        out[value] = entries
    return out


def main():
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=("audit", "formal"), default="formal")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--expect", type=int)
    args = parser.parse_args()
    root = args.root
    results_dir = args.results_dir or root/"collected"
    data = read(root/"data/manifest.json")
    official = runpy.run_path(str(root/"upstream/official_metric.py"))["TASKS"]["niah"]["metric_fn"]
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    rows = []
    for case in data["cases"]:
        ident = case["id"]
        dirs = {arm:results_dir/args.phase/arm/ident for arm in "CD"}
        if not all((p/"result.json").is_file() for p in dirs.values()):
            continue
        acc = {}
        hist = case["length"]-1
        for arm, path in dirs.items():
            result = read(path/"result.json")
            assert result["arm"] == arm and result["id"] == ident
            assert result["prompt_sha256_uint32le"] == case["prompt_sha256_uint32le"]
            assert result["prompt_tokens"] == hist+1 and result["cached_prompt_tokens"] in (None,0)
            pred = clean(result["answer"])
            hits = [v for v in case["outputs"] if v.lower() in pred.lower()]
            result.update(values=hits,pred=pred,official_recall=official([pred],[case["outputs"]]))
            chunks = path/"target-prefill-chunks.jsonl"
            if chunks.is_file():
                boundaries = [json.loads(line) for line in chunks.read_text().splitlines()]
                assert boundaries[0]["start"] == 0 and boundaries[-1]["end"] == case["length"]
                assert all(x["end"] == y["start"] for x,y in zip(boundaries,boundaries[1:]))
                assert all(x["count"] == x["end"]-x["start"] for x in boundaries)
                result["target_prefill_chunks"] = boundaries
            if (path/"verification-rounds.jsonl").is_file():
                tokens = result["output_ids"]
                origins = [None]*len(tokens)
                origins[0] = "target_prefill"
                coverage = 1
                for line in (path/"verification-rounds.jsonl").read_text().splitlines():
                    r = json.loads(line)
                    n = r["output_offset"]
                    # Overlap scheduling can finish a preceding warm request
                    # after the next request's pointer has been published.
                    if coverage == 1 and n != 1:
                        continue
                    if n >= len(tokens):
                        continue
                    accepted = r["accepted_draft_tokens"]
                    assert len(r["ids"]) == accepted+1
                    assert n == coverage
                    for j, ident_id in enumerate(r["ids"]):
                        k = n+j
                        if k >= len(tokens):
                            break
                        assert tokens[k] == ident_id and origins[k] is None,(case["id"],arm,k)
                        origins[k] = "accepted_draft" if j < accepted else "target_bonus"
                        coverage += 1
                assert coverage == len(tokens)
                result["token_origins"] = origins
                result["traced_commit_tokens"] = coverage
                result["value_origins"] = value_origins(tokenizer,tokens,result["answer"],origins,hits)
            acc[arm] = result
        assert acc["C"]["gpu"] == acc["D"]["gpu"]
        refresh_path = dirs["D"]/"refresh-0001.json"
        assert sha256(refresh_path.read_bytes()).hexdigest() == acc["D"]["first_refresh_sha256"]
        refresh = read(refresh_path)
        selected = refresh["selected_early_by_kv_head"]
        assert refresh["observers"] == 64 and refresh["block_size"] == 128
        assert refresh["history"] == hist and refresh["next_due"] == hist+128
        d_sets = [set(indices) | set(range(hist-2048,hist)) for indices in selected]
        assert len(d_sets) == 1 and len(d_sets[0]) == 4096
        for arm, path in dirs.items():
            trace = path/"read-ruler-prefill-last.json"
            if trace.is_file():
                row=read(trace)
                assert row["history"] == hist and row["query_count"] == hist+1
                expected = set(range(hist-4096,hist)) if arm=="C" else d_sets[0]
                assert set(row["positions"])==expected and row["physical_addresses_verified"]
        ev = {}
        for value, item in case["evidence"].items():
            lo, hi = item["tokens"]
            positions = set(range(lo,hi))
            ev[value] = dict(tokens=item["tokens"],far=hi<=hist-4096,
                             visible_C=positions.issubset(set(range(hist-4096,hist))),
                             covered_D_by_head=[len(positions & indices) for indices in d_sets],
                             visible_D_by_head=[positions.issubset(indices) for indices in d_sets])
        rows.append(dict(id=ident,gpu=acc["C"]["gpu"],key=case["key"],
                         prompt_tokens=case["length"],prompt_sha256=case["prompt_sha256_uint32le"],
                         answers=acc,evidence=ev,first_rift_history=hist,
                         d_refresh_count=len(list(dirs["D"].glob("refresh-*.json")))))
    if not rows:
        raise SystemExit("No verified C/D pairs")
    if args.expect is not None:
        assert len(rows) == args.expect, (len(rows),args.expect)
    out = {}
    for arm in "CD":
        a = [r["answers"][arm] for r in rows]
        out[arm] = dict(official_recall=official([r["pred"] for r in a],[list(x["evidence"]) for x in rows]),
                        all_four=sum(len(r["values"])==4 for r in a),
                        mean_tokens_per_round=mean((len(r["output_ids"])-1)/r["rounds"] for r in a),
                        pooled_tokens_per_round=sum(len(r["output_ids"])-1 for r in a)/sum(r["rounds"] for r in a),
                        sglang_reported_accept_length=mean(r["mean_tokens_per_round"] for r in a),
                        pooled_draft_acceptance=sum(r["accepted_drafts"] for r in a)/sum(r["proposed_drafts"] for r in a),
                        decode_tok_s=sum(len(r["output_ids"])-r.get("first_chunk_tokens",1) for r in a)/sum(r["decode_seconds"] for r in a),
                        ttft_seconds=mean(r["ttft_seconds"] for r in a),total_seconds=mean(r["total_seconds"] for r in a),
                        ttft_median=median(r["ttft_seconds"] for r in a),total_median=median(r["total_seconds"] for r in a))
    diffs = [len(r["answers"]["D"]["values"])-len(r["answers"]["C"]["values"]) for r in rows]
    far = [e for row in rows for e in row["evidence"].values() if e["far"]]
    summary = dict(phase=args.phase,count=len(rows),arms=out,
                   wins=dict(D=sum(x>0 for x in diffs),C=sum(x<0 for x in diffs),ties=sum(x==0 for x in diffs)),
                   far_evidence=dict(total=len(far),fully_visible_in_D=sum(any(e["visible_D_by_head"]) for e in far),
                                     partly_or_fully_visible_in_D=sum(any(e["covered_D_by_head"]) for e in far)),
                   only_one_prefill_selection=sum(row["d_refresh_count"]==1 for row in rows),
                   rows=rows)
    path=root/f"summary-{args.phase}.json"
    path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="rows"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
