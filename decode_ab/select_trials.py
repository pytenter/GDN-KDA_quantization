"""Choose long corroboration from same-card timings and exact independent trajectories."""
import json
from pathlib import Path
from statistics import median
import sys


def read(p):
    return json.loads(p.read_bytes())


def long_prefix_for(out, kind):
    recovery=out/"long_followup/accepted.json"
    if kind=="gdn" and recovery.is_file():
        return read(recovery)["prefix"]
    tested=[int(p.name[6:]) for p in (out/kind).glob("speed_*")
            if p.name[6:].isdigit() and int(p.name[6:])>4096 and any(p.glob("*.json"))]
    return max(tested,default=49152)


def select(out, kind):
    root=out/kind
    choices={}
    exact_pairs=set()
    for f in sorted((root/"speed_4096").glob("*.json")):
        if "__" not in f.stem:continue
        name,label=f.stem.split("__",1)
        rows=list((root/"replay").glob("*/"+label+"/"+name+".json"))
        t=read(f)
        if "median_paired" not in t:continue
        if len(rows)!=2 or not all(read(r).get("compare",{}).get("exact_all_positions") for r in rows):continue
        if not t["final_logits_same"] or not t["sampled_same"]:continue
        exact_pairs.add(name+"/"+label)
        # Choose one representative per operation with the best paired median; retain every raw comparison.
        key=(t["median_paired"],name+"/"+label)
        if key>choices.get(name,(0,"")):choices[name]=key
    long={key for value,key in choices.values()}
    if kind=="gdn":
        long.update(exact_pairs & {"shared_qk/H8","shared_group/H8","packed/H_col_16","packed/H_row_c_16"})
    # An AIME confirmation requires benefit in both orders at both prefix lengths.
    answers=[]
    long_prefix=long_prefix_for(out,kind)
    for key in long:
        name,label=key.split("/")
        prefix_files=[root/("speed_"+str(n))/(name+"__"+label+".json") for n in (4096,long_prefix)]
        if not all(p.exists() for p in prefix_files):continue
        rows=[read(p) for p in prefix_files]
        if all(r.get("final_logits_same") and r.get("sampled_same") and r["median_paired"]>1.01 and
               sum(v>1 for v in r["paired_speedup"])>=max(2,len(r["paired_speedup"])-1) for r in rows):
            answers.append(key)
    repeatable=list(answers)
    # A full free-generation control per model also covers a numerically exact
    # variant even if the speed test is inconclusive. Keep the FWHT question separate.
    if not answers and choices:
        answers.append(max(choices.values())[1])
    if kind=="kda":
        answers.append("fwht/H8")
    # The full value permutation changed held-out logits. Score one actual
    # request for this implementation without using its answer to select it.
    fold_label="SR_G32_8" if kind=="kda" else "DAMP16"
    fold_rows=[read(p)["compare"] for p in (root/"replay").glob("*/"+fold_label+"/fold_full.json")]
    if any(r["logits_differences"] for r in fold_rows):
        answers.append("fold_full/"+fold_label)
    return {"long":sorted(long),"answers":sorted(set(answers)),"repeatable_gain":sorted(repeatable),
            "rule":"Two exact held-out documents and matching timed final logits for long corroboration. Repeated benefit means median >1% at both lengths and all but at most one pair (at least two) favor candidate. Also score an exact free-generation control and divergent FWHT/full SR treatments."}


if __name__=="__main__":
    print(json.dumps(select(Path(sys.argv[1]),sys.argv[2])))
