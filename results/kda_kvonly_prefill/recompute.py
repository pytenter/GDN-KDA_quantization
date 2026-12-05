"""Recompute published same-device pairs from the redacted timing table."""

from argparse import ArgumentParser
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median


def stats(values):
    values = list(values)
    return dict(n=len(values), median=median(values), min=min(values), max=max(values)) if values else dict(n=0)


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    modes = ("FP_AR", "DIRECT_AR", "DIRECT_F", "KVONLY_DIRECT_F")
    cases = {(r["arm"],r["prompt_id"]):r for r in rows}
    assert len(rows) == len(cases) == 64
    prompt_ids = sorted(r["prompt_id"] for r in rows if r["arm"] == modes[-1])
    for r in rows:
        assert r["device"] == "RTX 4090" and r["arm"] in modes
        ttft, decode, e2e = (float(r[k]) for k in ("ttft_s","decode_s","e2e_s"))
        tokens = int(r["output_tokens"])
        assert ttft > 0 and decode > 0 and isclose(ttft + decode, e2e)
        assert 0 < tokens <= 1024 and r["stop"] in ("length","stop")
        assert isclose((tokens-1)/decode, float(r["decode_tok_s"]))
    groups = {mode:{key:stats(float(r[key]) for r in rows if r["arm"] == mode)
              for key in ("ttft_s","decode_tok_s","e2e_s","output_tokens")} for mode in modes}
    pairs = []
    comparisons = {}
    for mode in modes[:-1]:
        sample = []
        for ident in prompt_ids:
            a,b = (cases[arm,ident] for arm in (mode,modes[-1]))
            assert a["input_sha256"] == b["input_sha256"] and a["input_tokens"] == b["input_tokens"]
            at,bt,ad,bd,ae,be = (float(r[k]) for k in ("ttft_s","decode_tok_s","e2e_s") for r in (a,b))
            sample.append(dict(
                baseline=mode,prompt_id=ident,input_sha256=a["input_sha256"],
                output_identical=a["output_sha256"]==b["output_sha256"],
                baseline_output_tokens=int(a["output_tokens"]),kvonly_output_tokens=int(b["output_tokens"]),
                baseline_output_sha256=a["output_sha256"],kvonly_output_sha256=b["output_sha256"],
                baseline_stop=a["stop"],kvonly_stop=b["stop"],
                ttft_saved_s=at-bt,ttft_latency_reduction=1-bt/at,decode_throughput_ratio=bd/ad,
                e2e_saved_s=ae-be,e2e_speedup=ae/be,e2e_latency_reduction=1-be/ae,
            ))
        pairs.extend(sample)
        comparisons[mode] = {}
        for key, subset in (("all",sample),("identical_output",[r for r in sample if r["output_identical"]])):
            comparisons[mode][key] = dict(
                pairs=len(subset),e2e_faster=sum(r["e2e_saved_s"]>0 for r in subset),
                identical_outputs=sum(r["output_identical"] for r in subset),
                **{field:stats(r[field] for r in subset) for field in (
                    "ttft_saved_s","ttft_latency_reduction","decode_throughput_ratio","e2e_saved_s",
                    "e2e_speedup","e2e_latency_reduction")},
            )
    return dict(requests=len(rows), groups=groups, paired=comparisons),pairs


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent)
    cli.add_argument("--check", action="store_true", help="Verify committed derivatives without writing")
    args = cli.parse_args()
    summary,pairs = summarize(args.root / "timing.csv")
    output = {"summary.json":json.dumps(summary,indent=2)+"\n",
              "paired.jsonl":"".join(json.dumps(r)+"\n" for r in pairs)}
    for name,content in output.items():
        target = args.root / name
        if args.check:
            assert target.read_text() == content, name
        else:
            target.write_text(content)
