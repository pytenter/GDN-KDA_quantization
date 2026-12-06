"""Validate and summarize the public GDN result table without model artifacts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import csv
import json
import re


ROOT = Path(__file__).resolve().parent
METHODS = "ABD"


def parse_case(line):
    row = dict(line)
    for key in ("seed","gpu_slot","prompt_tokens","output_tokens","output_cap","first_tokens","verification_rounds"):
        row[key] = int(row[key])
    for key in ("first_seconds","elapsed_seconds"):
        row[key] = float(row[key])
    for key in ("correct","abstained"):
        assert row[key] in ("True","False")
        row[key] = row[key] == "True"
    return row


def summarize(root):
    manifest = json.loads((root/"manifest.json").read_bytes())
    with (root/"cases.csv").open(newline="") as stream:
        rows = [parse_case(row) for row in csv.DictReader(stream)]
    assert len(rows)==manifest["scored"]==manifest["planned"]==180
    assert len(manifest["owner_receipts"])==2
    assert len(manifest["workers"])==18 and all(w["cuda_graph"] for w in manifest["workers"])
    assert sorted((row["gpu_slot"],row["scored_requests"],row["exit_code"])
                  for row in manifest["owner_receipts"])==[(0,90,0),(1,90,0)]
    index = {}
    for row in rows:
        key = (row["problem_id"],row["seed"],row["method"])
        assert key not in index and row["gpu_slot"] in (0,1)
        assert row["finish"] in ("eos","length") and row["output_cap"]==81920
        assert 0<row["first_tokens"]<row["output_tokens"]<=row["output_cap"]
        assert row["finish"]!="length" or row["output_tokens"]==row["output_cap"]
        assert bool(row["verification_rounds"])==(row["method"]!="A")
        assert 0<row["first_seconds"]<row["elapsed_seconds"]
        assert all(re.fullmatch("[a-f0-9]{64}",row[field]) for field in (
            "prompt_sha256","output_sha256","result_sha256","score_sha256"))
        index[key] = row

    units = [(f"aime26_{q:02d}",seed) for q in range(1,31) for seed in (1,2)]
    assert set(index)=={(q,s,method) for q,s in units for method in METHODS}
    assert Counter(row["gpu_slot"] for row in rows)=={0:90,1:90}
    for q,seed in units:
        sample = [index[q,seed,method] for method in METHODS]
        for field in ("gpu_slot","prompt_sha256","prompt_tokens","output_cap"):
            assert len({row[field] for row in sample})==1
    arms = {}
    for method in METHODS:
        group = [index[q,seed,method] for q,seed in units]
        n_tokens = sum(row["output_tokens"] for row in group)
        wall = sum(row["elapsed_seconds"] for row in group)
        decode = sum(row["elapsed_seconds"]-row["first_seconds"] for row in group)
        generated = sum(row["output_tokens"]-row["first_tokens"] for row in group)
        arms[method] = dict(n=len(group),correct=sum(row["correct"] for row in group),
            finish=dict(sorted(Counter(row["finish"] for row in group).items())),
            abstained=sum(row["abstained"] for row in group),
            by_seed={str(seed):dict(n=30,correct=sum(row["correct"] for row in group if row["seed"]==seed)) for seed in (1,2)},
            output_tokens=n_tokens,end_to_end_tok_s=n_tokens/wall,decode_tok_s=generated/decode)
    pairs = {}
    for line in (root/"paired.jsonl").read_text().splitlines():
        row = json.loads(line)
        q,seed,a,b = (row[n] for n in ("problem_id","seed","left","right"))
        key = (q,seed,a,b)
        assert key not in pairs and a+b in ("AB","AD","BD")
        x,y = (index[q,seed,method] for method in (a,b))
        assert row["gpu_slot"]==x["gpu_slot"]==y["gpu_slot"]
        assert row["left_correct"]==x["correct"] and row["right_correct"]==y["correct"]
        assert row["same_output"]==(x["output_sha256"]==y["output_sha256"])
        assert 0<=row["common_prefix_tokens"]<=min(x["output_tokens"],y["output_tokens"])
        pairs[key] = row
    assert set(pairs)=={(q,s,a,b) for q,s in units for a,b in ("AB","AD","BD")}
    compared = {}
    for a,b in ("AB","AD","BD"):
        group = [pairs[q,seed,a,b] for q,seed in units]
        prefix = [row["common_prefix_tokens"] for row in group]
        gained = [[r["problem_id"],r["seed"]] for r in group if r["right_correct"] and not r["left_correct"]]
        lost = [[r["problem_id"],r["seed"]] for r in group if r["left_correct"] and not r["right_correct"]]
        compared[f"{a}_vs_{b}"] = dict(n=len(group),gained=gained,lost=lost,same_outputs=sum(r["same_output"] for r in group),
            common_prefix_tokens=dict(min=min(prefix),median=median(prefix),max=max(prefix)),
            prefix_shorter_than_16=sum(n<16 for n in prefix))
    return dict(scored=len(rows),arms=arms,paired=compared)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(summarize(ROOT),indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    path=ROOT/"summary.json"
    if args.check:
        assert path.read_text()==data
        print("Verified 180 scores, 60 matched problem/seed pairs per comparison.")
    else:
        path.write_text(data)
