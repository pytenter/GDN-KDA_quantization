"""Run the new deployment against a shared offline queue on one device."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ARMS = (("F","lq"),("F","fp"),("B","fp"),("B","lq"),("A","lq"),("A","fp"))


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value,indent=2,allow_nan=False) + "\n")
    pending.replace(path)


def run(out, base, model, strategy, precision, smoke):
    batch, count, repeats = (8,16,1) if smoke else (64,128,3)
    parent=out/f"{model}-{precision}-{strategy}"
    parent.mkdir(parents=True,exist_ok=True)
    pointer=parent/"accepted.json"
    if pointer.exists():
        accepted=read(pointer)
        assert read(out/accepted["receipt"]/"exit.json")["returncode"]==0
        return accepted
    path=parent/str(time.time_ns())
    log=path.with_suffix(".log")
    argv=[sys.executable,"-B","-u",str(HERE/"offline_case.py"),"--base",str(base),"--out",str(path),
          "--model",model,"--strategy",strategy,"--precision",precision,
          "--batch",str(batch),"--requests",str(count),"--repeats",str(repeats)]
    print("START 3D",model,strategy,precision,"batch",batch,path.name,flush=True)
    with log.open("x") as stream:
        code=subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
    path.mkdir(exist_ok=True)
    save(path/"exit.json",dict(returncode=code,argv=argv))
    if code!=0:
        print("FAILED 3D",model,strategy,precision,str(log),flush=True)
        return None
    data=read(path/"summary.json")
    assert (data["repeats"],data["max_concurrency"],data["requests"])==(repeats,batch,count)
    row=dict(model=model,strategy=strategy,precision=precision,status="accepted",
             receipt=str(path.relative_to(out)), **data)
    save(pointer,row)
    print("DONE 3D",model,strategy,precision,f"{data['tok_s']:.3f} tok/s",flush=True)
    return row


def summarize(out, results, expected):
    rows, pairs = [], []
    for m in ("gdn","kda"):
        selected = [r for r in results if r["model"]==m]
        assert len({json.dumps(read(out/r["receipt"]/"manifest.json")["inputs"]) for r in selected})<=1
        full = {}
        for arm in selected:
            runs=[read(out/arm["receipt"]/f"r{i}.json") for i in range(1,arm["repeats"]+1)]
            full[arm["strategy"],arm["precision"]]=runs
            rows.extend(dict(model=m,strategy=arm["strategy"],precision=arm["precision"],repeat=i,
                         seconds=r["seconds"],output_tokens=r["output_tokens"],input_tokens=r["input_tokens"],
                         tok_s=r["output_tokens"]/r["seconds"],median_ttft_seconds=r["median_ttft_seconds"],
                         peak_reserved_gib=r["peak_reserved_bytes"]/2**30,
                         graph_replays=r["graph_replays"],receipt=arm["receipt"]) for i,r in enumerate(runs,1))
        for key in (("A","lq"),("F","fp"),("F","lq"),("B","lq")):
            if key in full and ("A","fp") in full:
                ratios=[r["tok_s"]/a["tok_s"] for r,a in zip(full[key],full["A","fp"],strict=True)]
                pairs.append(dict(model=m,strategy=key[0],precision=key[1],baseline="FP32-A",
                                  matched_repeat_ratios=ratios,median=median(ratios)))
    if rows:
        with (out/"timing.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save(out/"summary.json",dict(accepted=len(results),expected=expected,arms=results,
                                ratios_against_fp32_a=pairs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--model",choices=("gdn","kda"),nargs="+",default=("gdn","kda"))
    args=p.parse_args()
    metric=args.out/"3d-length-batched"
    out=metric/("qualification" if args.smoke else "formal")
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    expected=len(args.model)*(1 if args.smoke else len(ARMS))
    for model in args.model:
        if not args.smoke:
            proof=metric/"qualification"/f"{model}-lq-F/accepted.json"
            if not proof.exists():
                print("Missing offline dynamic-path qualification",model,flush=True)
                continue
        for strategy,precision in (ARMS[:1] if args.smoke else ARMS):
            row=run(out,args.base,model,strategy,precision,args.smoke)
            if row is not None:
                results.append(row)
            summarize(out,results,expected)
    if len(results)!=expected:
        raise SystemExit("Incomplete offline throughput measurement")


if __name__=="__main__":
    main()
