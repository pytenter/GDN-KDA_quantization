#!/usr/bin/env python3
"""Build the frozen KDA overnight task lists. This program does not launch GPU work.
Run python3 make_schedule.py REPO_ROOT NEW_OUTPUT_DIR. Uses Python 3.10+ stdlib.
"""
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

REF = "5568401d3f48999aed9abccf35287e763782b391"
D = "kda_mtp_p32d_joint_20261219_2045"
DIGESTS = {
    "inputs.csv":"dc6cfb6c857ae3bef9f114e14f26d4d5b0c3adc4a82e0ee21546adaff28de2f5",
    "short.json":"4d87fb87b533ec2fee1488fcc4a4d916f03fbbb0edb07f7265a7c0ef54d009a6",
    "replay_branches.jsonl.gz":"4eb4479dd42009a00035493e4ac9713475308591b0f6da8392210c82953828ad",
}
BLOCKS = ("LC", "LD", "MC", "MD")
PASSES = [("LC",1), ("LC",2), ("LD",1), ("MC",1), ("MD",1),
          ("MD",2), ("MC",2), ("LD",2)]
ARMS = ("P2", "OF1", "C0", "H1", "H2", "H3", "H4", "H5")
AA = [
    "h02-BCAD h25-ABDC h18-DACB h26-DACB v098-BCAD h11-CDBA v104-DACB v096-BCAD h05-CDBA v103-ABDC v107-DACB h21-ABDC v110-CDBA h10-BCAD v093-CDBA v092-ABDC",
    "h18-ABDC v110-DACB h21-BCAD v096-CDBA h02-CDBA h10-CDBA v098-CDBA v107-ABDC v093-DACB v092-BCAD v104-ABDC v103-BCAD h26-ABDC h05-DACB h11-DACB h25-BCAD",
    "v093-ABDC h02-DACB h10-DACB v098-DACB h25-CDBA v096-DACB h05-ABDC v092-CDBA v104-BCAD h11-ABDC h21-CDBA v110-ABDC h26-BCAD h18-BCAD v103-CDBA v107-BCAD",
    "h10-ABDC h21-DACB v092-DACB v104-CDBA h11-BCAD v098-ABDC h18-CDBA v103-DACB v107-CDBA h26-CDBA h25-DACB h02-ABDC v093-BCAD v096-ABDC h05-BCAD v110-BCAD",
]
AA_HASH = "061ba880bab3cc69685871f012fe3d99922b6eb26f337426434dd7ddde124b70"

def digest(b):
    return hashlib.sha256(b).hexdigest()

def verify(ok, msg):
    if not ok:
        raise ValueError(msg)

def encode(fields, rows):
    buf = io.StringIO(newline="")
    wr = csv.writer(buf)
    wr.writerow(fields.split())
    wr.writerows(rows)
    return buf.getvalue().encode()

def source_data(root):
    d = root/"results"/D
    for name, fingerprint in DIGESTS.items():
        verify(digest((d/name).read_bytes()) == fingerprint, f"Unexpected input {name}. Check the reference revision.")
    with (d/"inputs.csv").open(encoding="utf-8-sig", newline="") as f:
        sub = [r for r in csv.DictReader(f) if r["group"]=="speed32"]
    meta = {r["key"]:r for r in sub}
    verify(len(sub)==len(meta)==16, "16 unique questions required")
    bank = json.loads((d/"short.json").read_bytes())
    cover = Counter()
    for k,r in meta.items():
        b = bank[r["fold"]]
        verify(k in b["test"] and k not in b["train"], "fold mismatch")
        cover[r["entropy"],int(r["fold"])] += 1
    verify(len(cover)==8 and set(cover.values())=={2}, "stratum mismatch")
    with gzip.open(d/"replay_branches.jsonl.gz", "rt", encoding="utf-8") as f:
        a = [json.loads(t) for t in f]
    strict = [(x["key"],int(x["pos"]),x["prefix_sha"]) for x in a if x["strict"]]
    verify(all(x["strict"]==(int(x["remaining"])>4) for x in a), "strict definition mismatch")
    verify(len(strict)==len(set((k,p) for k,p,_ in strict))==124, "anchor count mismatch")
    verify(set(k for k,p,h in strict)==set(meta), "anchor keys")
    return meta, sorted(strict)

def natural(meta):
    # An 8-treatment Williams design, independently balanced within each entropy stratum.
    # Each second pass reverses both question and method order from pass one.
    result = []
    for wave,(block,rep) in enumerate(PASSES,1):
        arms = [a if a in ("P2","OF1") else f"{block}_{a}" for a in ARMS]
        b = BLOCKS.index(block)
        seq = []
        for entropy in ("high", "low"):
            avail = sorted((k for k in meta if meta[k]["entropy"]==entropy),
                           key=lambda k:digest((block+"|"+k).encode()))
            for i,k in enumerate(avail):
                shift = (i+2*b+(3 if entropy=="low" else 0))%8
                m = [arms[(j+shift)%8] for j in (0,1,7,2,6,3,5,4)]
                seq.append((i, (int(entropy=="low")+b)%2, k, m))
        seq.sort()
        if rep==2:
            seq = [(i,t,k,list(reversed(m))) for i,t,k,m in reversed(seq)]
        for e in ("high","low"):
            matrix = [m for i,t,k,m in seq if meta[k]["entropy"]==e]
            pos = Counter((slot,a) for row in matrix for slot,a in enumerate(row))
            edges = Counter(pair for row in matrix for pair in zip(row,row[1:]))
            verify(len(pos)==64 and set(pos.values())=={1},"position imbalance")
            verify(len(edges)==56 and set(edges.values())=={1} and all(a!=c for a,c in edges),"order imbalance")
        for i,t,k,arm_list in seq:
            for slot,method in enumerate(arm_list,1):
                tag = f"nat-{block}-r{rep}-{k}-{method}"
                result.append([len(result)+1,tag,wave,block,rep,k,meta[k]["entropy"],meta[k]["fold"],slot,method])
    verify(len(result)==len({x[1] for x in result})==1024,"duplicate/missing natural jobs")
    return encode("seq task_id wave block rep key entropy fold slot method",result)

def replay(meta,anchors):
    result = []
    for block in BLOCKS:
        arms = ["P3"]+[a if a in ("P2","OF1") else f"{block}_{a}" for a in ARMS]
        for k,p,h in anchors:
            order = sorted(arms, key=lambda m:digest((block+"|"+h+"|"+m).encode()))
            for rep in range(1,4):
                shift = 3*(rep-1)
                for slot,method in enumerate(order[shift:]+order[:shift],1):
                    tag = f"rep-{block}-r{rep}-{k}-{p}-{method}"
                    result.append([len(result)+1,tag,block,rep,k,meta[k]["entropy"],meta[k]["fold"],p,h,slot,method])
    verify(len(result)==len({x[1] for x in result})==13392, "duplicate/missing replay jobs")
    return encode("seq task_id block rep key entropy fold pos prefix_sha slot method",result)

def aa(meta):
    rows = []
    for p, order in enumerate(AA,1):
        for item in order.split():
            code,arms = item.split("-")
            k = {"h":"he-speed32-","v":"v3-speed32-"}[code[0]] + code[1:]
            for slot,arm in enumerate(arms,1):
                dispatch = dict(A="P2",B="P2",C="DF0",D="OF1")[arm]
                rows.append([len(rows)+1,(p+1)//2,p,k,meta[k]["entropy"],meta[k]["fold"],slot,arm,dispatch])
    raw = encode("seq session pass_id key entropy fold slot arm_label dispatch_method",rows)
    verify(len(rows)==256 and digest(raw)==AA_HASH, "A/A schedule mismatch")
    return raw

def build(root):
    meta,anchors = source_data(root)
    files = {"natural.csv":natural(meta),"replay.csv":replay(meta,anchors),"KDA_P32e_schedule.csv":aa(meta)}
    spec = dict(reference=REF,input_sha256=DIGESTS,files={n:digest(b) for n,b in files.items()},
                trainable_policies=24,outer_folds=4,strict=124,full_natural=1024,full_replay=13392,aa_if_missing=256,
                passes=PASSES, note="Schedules, not completed runs. No stage is performance-gated.")
    files["schedule.json"] = (json.dumps(spec,indent=2)+"\n").encode()
    return files

if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("Usage: python3 make_schedule.py REPO_ROOT NEW_OUTPUT_DIR")
    files = build(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    for name,raw in files.items():
        with (out/name).open("xb") as f:
            f.write(raw)
        print(name, digest(raw))
