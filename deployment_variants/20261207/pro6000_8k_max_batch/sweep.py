"""Locate the highest common 8K batch with real graphs and full timing receipts."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys


HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/"pro6000_batch128"))
import suite


read,save=suite.read,suite.save
LIMITS={"kv_pool_limit","device_memory"}
OOM=re.compile(r"OutOfMemoryError|CUDA out of memory|no available memory for the cache blocks"
               r"|insufficient .*free memory|free memory .*less than desired GPU memory",re.I)
WORST_FIRST=(("F","lq"),("B","lq"),("A","lq"),("F","fp"),("B","fp"),("A","fp"))


class Scan:
    def __init__(self,out,base,reference,model):
        self.out,self.base,self.reference,self.model=out,base,reference,model
        self.index=out/"index.jsonl"
        self.rows={}
        if self.index.exists():
            for line in self.index.read_text().splitlines():
                row=json.loads(line)
                self.rows[self.key(row)]=row
        baseline=read(reference/"summary.json")
        for point in baseline["points"]:
            if (point["model"],point["context"])==(model,8192):
                assert point["repeats"]==3
        self.baseline_model=[r for r in map(json.loads,(reference/"index.jsonl").read_text().splitlines())
                             if r["model"]==model and r["context"]==8192 and r["status"]=="accepted"]
        assert len({suite.checks.key_for(r) for r in self.baseline_model})==18
        r=next(r for r in self.baseline_model if (r["strategy"],r["precision"],r["repeat"])==("F","lq",1))
        path=reference/r["receipt"]
        assert suite.sha(path/"manifest.json")==r["manifest_sha256"]
        assert suite.sha(path/"timing.json")==r["timing_sha256"]
        self.input_rows=list(read(path/"manifest.json")["inputs"].items())
        a=read(path/"capacity_admission.json")
        self.page=a["physical_kv_bytes_per_block"]
        self.null=a["unavailable_blocks"]
        if "blocks" in a:
            self.per_request=a["blocks"]["synchronized_max_commit"]["blocks_per_request"]
        else:
            # At 8K, both ends of the synchronized 64-round interval
            # remain inside the same 544-token attention block.
            self.per_request=max(s["per_request_blocks"] for s in a["stages"])
            assert self.model=="gdn" and self.per_request==28

    @staticmethod
    def key(r):
        return r["phase"],r["batch"],r["strategy"],r["precision"],r["repeat"]

    def trial(self,batch,strategy,precision,repeat,probe=False):
        phase="graph_admission" if probe else "formal"
        key=phase,batch,strategy,precision,repeat
        if key in self.rows:
            old=self.rows[key]
            if old["status"]=="accepted":
                for f,h in old["files"].items():
                    assert suite.sha(self.out/old["receipt"]/f)==h
            return old
        kv_bytes=self.page*(self.per_request*batch+self.null)
        p,log,rc=suite.child(self.out,f"{phase}/b{batch}-{precision}-{strategy}-r{repeat}",
                             HERE/"capacity_case.py",self.base,
                             ["--model",self.model,"--batch",str(batch),"--strategy",strategy,
                              "--precision",precision,"--repeat",str(repeat),"--kv-cache-bytes",str(kv_bytes)]
                             + (["--probe"] if probe else []))
        row=dict(model=self.model,context=8192,batch=batch,phase=phase,strategy=strategy,precision=precision,
                 repeat=repeat,explicit_kv_cache_memory_bytes=kv_bytes,returncode=rc,
                 receipt=str(p.relative_to(self.out)),log=str(log.relative_to(self.out)))
        if rc!=0:
            last=log.read_text(errors="replace").splitlines()[-120:]
            row.update(status="kv_pool_limit" if rc==42 else "device_memory" if any(OOM.search(s) for s in last) else "failed",
                       tail=last[-12:])
        else:
            try:
                admission=read(p/"capacity_admission.json")
                assert admission["batch"]==batch and admission["explicit_cache_bytes"]==kv_bytes
                if probe:
                    assert admission["admitted"] and not admission["executed_prefill"]
                    row["status"]="admitted"
                else:
                    suite.BATCH=suite.checks.BATCH=batch
                    suite.POOL[self.model,8192]=kv_bytes
                    m,t=suite.validate(self.out,row)
                    first=list(m["inputs"].items())[:128]
                    assert [(k,v["tokens"],v["sha256"]) for k,v in first]==[
                        (k,v["tokens"],v["sha256"]) for k,v in self.input_rows]
                    row.update(status="accepted",tok_s=t["committed"]/t["seconds"],seconds=t["seconds"],
                               committed=t["committed"],peak_reserved_bytes=t["peak_reserved_bytes"],
                               input_sha256=suite.checks.sha256(json.dumps(m["inputs"]).encode()).hexdigest())
                row["files"]={f.name:suite.sha(f) for f in p.glob("*.json")}
            except (OSError,KeyError,AssertionError,ValueError) as e:
                row.update(status="failed",detail=repr(e))
        self.rows[key]=row
        suite.checks.append_receipt(self.index,row)
        print(self.model,phase,batch,strategy,precision,repeat,row["status"],flush=True)
        return row

    def admit(self,batch):
        row=self.trial(batch,"F","lq",0,probe=True)
        if row["status"]=="admitted":
            return True
        if row["status"] in LIMITS:
            return False
        raise RuntimeError(f"{self.model} admission failed for {batch}: {row['log']}")

    def full_round(self,batch,repeat,order):
        stats=[]
        for strategy,precision in order:
            row=self.trial(batch,strategy,precision,repeat)
            if row["status"] in LIMITS:
                return False
            if row["status"]!="accepted":
                raise RuntimeError(f"{self.model} timing failed for {batch}: {row['log']}")
            stats.append(row)
        assert len({r["input_sha256"] for r in stats})==1
        return True

    def run(self):
        lo=128
        hi=132 if self.model=="gdn" else 448
        # These are admission probes. Credit for throughput requires full
        # prefill, real full-batch graph replays, and all six methods.
        while self.admit(hi):
            lo,hi=hi,hi+(4 if self.model=="gdn" else 32)
        while hi-lo>1:
            mid=(hi+lo)//2
            if self.admit(mid):
                lo=mid
            else:
                hi=mid
        batch=lo
        while batch>128:
            if self.full_round(batch,1,WORST_FIRST):
                break
            batch-=1
        if batch==128:
            valid=self.baseline_model
        else:
            valid=[r for r in self.rows.values() if r["batch"]==batch and r["status"]=="accepted"]
        expected_repeats=3 if batch==128 else 1
        assert len(valid)==6*expected_repeats and len({r["input_sha256"] for r in valid})==1
        results=[dict(strategy=s,precision=p,tok_s=median(
                 r["tok_s"] for r in valid if (r["strategy"],r["precision"])==(s,p)))
                 for s,p in suite.ARMS]
        failures=[r for r in self.rows.values() if r["batch"]==batch+1 and r["status"] in LIMITS]
        assert failures, "The next candidate lacks a recorded capacity failure"
        with (self.out/"timing.csv").open("w",newline="") as f:
            fields=("model","context","batch","strategy","precision","repeat","tok_s","receipt")
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(valid)
        save(self.out/"summary.json",dict(model=self.model,context=8192,max_common_batch=batch,
             repeats_per_arm=expected_repeats,admission_upper=hi,reused_batch128=batch==128,points=results,
             upper_failure=failures,attempt_count=len(self.rows)))
        print("MAX_COMMON_BATCH",self.model,batch,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--base",type=Path,default=suite.checks.BASE)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--model",choices=("gdn","kda"),nargs="+",default=("gdn","kda"))
    args=parser.parse_args()
    failures=[]
    for model in args.model:
        out=args.out/model
        out.mkdir(parents=True,exist_ok=True)
        try:
            Scan(out,args.base,args.reference,model).run()
        except (AssertionError,KeyError,OSError,RuntimeError,ValueError) as e:
            failure=dict(model=model,error=repr(e))
            save(out/"failure.json",failure)
            failures.append(model)
            print("SWEEP_FAILED",failure,flush=True)
    if failures:
        raise SystemExit(f"Incomplete capacity sweeps: {failures}")


if __name__=="__main__":
    main()
