"""Summarize same-GPU request pairs and preserve any output divergence."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from statistics import mean, median
import csv
import json

from audit_gate import compare_manifests, digest, read


def stats(data):
    values = list(data)
    if not values:
        return dict(n=0)
    return dict(n=len(values),mean=mean(values),median=median(values),min=min(values),max=max(values))


def divergence(a,b):
    for idx,(x,y) in enumerate(zip_longest(a,b)):
        if x != y:
            return dict(offset=idx, original_token=x, kvonly_token=y)
    return None


def main():
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("original",type=Path)
    args = cli.parse_args()
    root = args.root
    fixed = read(root / "fixed_prompts.json")
    gate = read(root / "qualification.json")
    ids = fixed["ids"]
    assert fixed == read(args.original/"fixed_prompts.json")
    assert gate["pass_exact"] and gate["n"] == len(ids) == 16
    assert [case["prompt_id"] for case in gate["cases"]] == ids
    configs = {}
    for group,mode in (("audit",True),("formal",False)):
        old,new = (root/f"{group}-{arm}" for arm in ("original","kvonly"))
        for p in (old,new):
            assert (p/"exit.code").read_text().strip()=="0"
        a,b = (read(p/"manifest.json") for p in (old,new))
        compare_manifests(a,b,ids,mode)
        archived = read(args.original/"card_2/DIRECT_F/manifest.json")
        for key in ("gpu_uuid","argv","all_inputs_verified","sglang","torch","triton",
                    "target_checkpoint_index_sha256","target_model_tokenizer_sha256","draft_sha256"):
            assert a[key] == archived[key], key
        assert read(old/"route.json") == read(new/"route.json") == read(args.original/"card_2/DIRECT_F/route.json")
        configs[group] = dict(original=a,kvonly=b,route=read(new/"route.json"))
        if mode:
            assert gate["original_manifest_sha256"] == digest(old/"manifest.json")
            assert gate["kvonly_manifest_sha256"] == digest(new/"manifest.json")
            for case in gate["cases"]:
                ident = case["prompt_id"]
                assert [digest(p/ident/"kvonly-audit.json") for p in (old,new)] == case["audit_hashes"]
    assert configs["audit"]["original"]["source_sha256"] == configs["formal"]["original"]["source_sha256"]
    old,new = (root/f"formal-{arm}" for arm in ("original","kvonly"))
    rows,pairs = [],[]
    for ident in ids:
        a,b = (read(p/ident/"result.json") for p in (old,new))
        for mode,r in (("original",a),("kvonly",b)):
            assert r["id"] == ident and r["arm"] == "DIRECT_F"
            assert r["input_sha256_uint32le"] == fixed["input_tokens"][ident]["sha256"]
            assert r["prompt_tokens"] == fixed["input_tokens"][ident]["pad"]
            assert r["cached_prompt_tokens"] == 0 and r["initial_refreshes"] == 1
            assert r["completion_tokens"] == len(r["output_ids"]) <= 1024
            assert sha256(array("I",r["output_ids"]).tobytes()).hexdigest() == r["output_sha256_uint32le"]
            assert r["finish"]["type"] in ("stop","length")
            if r["finish"]["type"] == "stop":
                assert r["output_ids"][-1] == 156895 and 156895 not in r["output_ids"][:-1]
            else:
                assert r["completion_tokens"] == 1024 and 156895 not in r["output_ids"]
            assert r["end_to_end_seconds"] > r["ttft_seconds"] > 0
            assert r["proposed_tokens"] == 3*r["rounds"]
            rows.append(dict(mode=mode, prompt_id=ident, input_sha256=r["input_sha256_uint32le"],
                input_tokens=r["prompt_tokens"], output_sha256=r["output_sha256_uint32le"],
                output_tokens=r["completion_tokens"], stop=r["finish"]["type"],
                ttft_s=r["ttft_seconds"], decode_s=r["decode_seconds"], e2e_s=r["end_to_end_seconds"],
                decode_tok_s=r["decode_tok_s"], verify_rounds=r["rounds"], accepted_drafts=r["accepted_tokens"],
                decode_refreshes=r["decode_refreshes"]))
        split = divergence(a["output_ids"], b["output_ids"])
        pairs.append(dict(prompt_id=ident,input_sha256=a["input_sha256_uint32le"],exact=split is None,
            first_divergence=split,original_tokens=a["completion_tokens"],kvonly_tokens=b["completion_tokens"],
            original_stop=a["finish"]["type"],kvonly_stop=b["finish"]["type"],
            ttft_saved_s=a["ttft_seconds"]-b["ttft_seconds"],ttft_speedup=a["ttft_seconds"]/b["ttft_seconds"],
            ttft_latency_reduction=1-b["ttft_seconds"]/a["ttft_seconds"],
            e2e_saved_s=a["end_to_end_seconds"]-b["end_to_end_seconds"],
            e2e_speedup=a["end_to_end_seconds"]/b["end_to_end_seconds"],
            e2e_latency_reduction=1-b["end_to_end_seconds"]/a["end_to_end_seconds"],
            decode_throughput_ratio=b["decode_tok_s"]/a["decode_tok_s"],
            identical_verify_counts=all(a[k]==b[k] for k in ("rounds","accepted_tokens","decode_refreshes"))))
    with (root/"timing.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root/"paired.jsonl").write_text("".join(json.dumps(p)+"\n" for p in pairs))
    numerical = {}
    for label,items in (("all",pairs),("matched_output",[p for p in pairs if p["exact"]])):
        numerical[label] = {key:stats(p[key] for p in items)
                            for key in ("ttft_saved_s","ttft_speedup","ttft_latency_reduction","e2e_saved_s",
                                        "e2e_speedup","e2e_latency_reduction","decode_throughput_ratio")}
    groups = {}
    for mode in ("original","kvonly"):
        groups[mode] = {key:stats(r[key] for r in rows if r["mode"]==mode)
                        for key in ("ttft_s","e2e_s","decode_tok_s","output_tokens")}
    summary = dict(qualified=gate["n"], formal_pairs=len(pairs), exact_outputs=sum(p["exact"] for p in pairs),
                   identical_verify_counts=sum(p["identical_verify_counts"] for p in pairs),
                   groups=groups,paired=numerical)
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (root/"manifest.json").write_text(json.dumps(dict(fixed=fixed,configurations=configs,
        qualification_sha256=digest(root/"qualification.json")),indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
